#pragma once
#ifdef abs
#undef abs  // Arduino SAMD macro conflicts with std::abs in the reference kernels.
#endif
// Static single-batch executor for the trusted H32 student export only.
// Chirale 2.0.0 provides the FlatBuffer schema, quantization and INT8 kernels.
// No MicroInterpreter, model copy, float FC or float softmax.
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
namespace student {
using namespace tflite;
struct TensorView {
  int n, zp;
  float scale;
  const int8_t *rom;
  int8_t *ram;
  const int8_t *data() const { return rom ? rom : ram; }
};
struct Step {
  int op;
  TensorView *x, *w, *y;
  const int32_t *bias;
  FullyConnectedParams fc;
  ArithmeticParams sub;
};
static TensorView tensors[40], *input, *prob, *power;
static Step steps[16];
static SoftmaxParams sm;
static int count, used;
alignas(16) static int8_t workspace[5632];
static bool allocate(TensorView& t) {
  if(t.n<=0 || t.n>int(sizeof(workspace))-used || t.data()) return false;
  t.ram=workspace+used; used+=t.n; return true;
}
static const char* prepare() {
  if (sizeof(g_model)!=157648 || g_model_len!=sizeof(g_model) || !ModelBufferHasIdentifier(g_model))
    return "H32 INT8 model expected (157648 B)";
  const auto *model=GetModel(g_model);
  if(model->version()!=3 || model->subgraphs()->size()!=1) return "model schema";
  const auto *g=model->subgraphs()->Get(0);
  const int nt=g->tensors()->size();
  if(nt>40 || g->operators()->size()>16 || g->inputs()->size()!=1 || g->outputs()->size()!=2)
    return "graph shape";
  for(int i=0;i<nt;i++){
    const auto *t=g->tensors()->Get(i);
    auto &v=tensors[i]; v.n=1;
    if(t->shape()) for(int d:*t->shape()){
      if(d<=0 || d>157648/v.n) return "tensor dimensions";
      v.n*=d;
    }
    if(t->buffer()>=model->buffers()->size()) return "buffer index";
    auto *bytes=model->buffers()->Get(t->buffer())->data();
    if(bytes && bytes->size()){
      if(bytes->size()!=v.n*(t->type()==TensorType_INT8?1u:4u)) return "constant size";
      v.rom=reinterpret_cast<const int8_t*>(bytes->data());
    }
    if(t->type()==TensorType_INT32 && v.rom) continue; // FC bias or reshape dimensions
    if(t->type()!=TensorType_INT8) return "tensor type";
    auto *q=t->quantization();
    if(!q || !q->scale() || !q->zero_point() || q->scale()->size()!=1 || q->zero_point()->size()!=1)
      return "per-tensor INT8 required";
    v.scale=q->scale()->Get(0); v.zp=q->zero_point()->Get(0);
    if(!(v.scale>0) || v.zp < -128 || v.zp > 127) return "INT8 scale or zero point";
  }
  auto valid=[nt](int i){ return i>=0 && i<nt; };
  if(!valid(g->inputs()->Get(0))) return "input index";
  input=tensors+g->inputs()->Get(0);
  if(input->n!=4410 || !allocate(*input)) return "input";
  int nsm=0;
  for(const auto *op:*g->operators()){
    if(op->opcode_index()>=model->operator_codes()->size() || !op->inputs()->size() ||
       op->outputs()->size()!=1 || !valid(op->inputs()->Get(0)) || !valid(op->outputs()->Get(0)))
      return "op indices";
    const auto *code=model->operator_codes()->Get(op->opcode_index());
    int k=code->builtin_code(); if(!k) k=code->deprecated_builtin_code();
    auto &a=tensors[op->inputs()->Get(0)], &y=tensors[op->outputs()->Get(0)];
    if(!a.data() || !a.scale || !y.scale || y.data()) return "op tensor";
    if(k==BuiltinOperator_RESHAPE){
      if(!a.ram || y.n!=a.n || y.scale!=a.scale || y.zp!=a.zp) return "reshape";
      y.ram=a.ram; continue;
    }
    if(!allocate(y)) return "activation workspace";
    Step &s=steps[count++]; s.x=&a; s.y=&y; s.op=k;
    if(k==BuiltinOperator_SOFTMAX){
      auto *o=op->builtin_options_as_SoftmaxOptions();
      if(++nsm!=1 || a.n!=200 || y.n!=200 || y.zp!=-128 || y.scale!=1.f/256 ||
         !o || !(o->beta()>0.f)) return "softmax";
      auto *shape=g->tensors()->Get(op->inputs()->Get(0))->shape();
      if(!shape || !shape->size() || shape->Get(shape->size()-1)!=10) return "softmax axis";
      int shift=0; PreprocessSoftmaxScaling(o->beta(),a.scale,5,&sm.input_multiplier,&shift);
      sm.input_left_shift=shift;
      sm.diff_min=-CalculateInputRadius(5,sm.input_left_shift);
      continue;
    }
    if(op->inputs()->size()<2 || !valid(op->inputs()->Get(1))) return "operand index";
    auto &b=tensors[op->inputs()->Get(1)]; s.w=&b;
    if(!b.data() || !b.scale) return "operand";
    if(k==BuiltinOperator_FULLY_CONNECTED){
      auto *o=op->builtin_options_as_FullyConnectedOptions();
      if(!o || o->weights_format()!=FullyConnectedOptionsWeightsFormat_DEFAULT || !b.rom ||
         !a.ram || b.n!=a.n*y.n || op->inputs()->size()>3) return "FC layout";
      if(op->inputs()->size()==3 && op->inputs()->Get(2)!=-1){
        int j=op->inputs()->Get(2);
        if(!valid(j) || !tensors[j].rom || tensors[j].n!=y.n ||
           g->tensors()->Get(j)->type()!=TensorType_INT32 || (uintptr_t(tensors[j].rom)&3)) return "FC bias";
        s.bias=reinterpret_cast<const int32_t*>(tensors[j].rom);
      }
      auto &p=s.fc;
      p.input_offset=-a.zp; p.weights_offset=-b.zp; p.output_offset=y.zp;
      QuantizeMultiplier(double(a.scale)*b.scale/y.scale,&p.output_multiplier,&p.output_shift);
      auto act=o->fused_activation_function();
      if(act!=ActivationFunctionType_NONE && act!=ActivationFunctionType_RELU) return "FC activation";
      p.quantized_activation_min=act==ActivationFunctionType_RELU ? y.zp : -128;
      p.quantized_activation_max=127;
    } else if(k==BuiltinOperator_SUB){
      auto *o=op->builtin_options_as_SubOptions();
      if((a.n!=1 && a.n!=y.n) || (b.n!=1 && b.n!=y.n)) return "SUB shape";
      auto act=o?o->fused_activation_function():ActivationFunctionType_NONE;
      if(act!=ActivationFunctionType_NONE && act!=ActivationFunctionType_RELU) return "SUB activation";
      auto &p=s.sub; p.input1_offset=-a.zp; p.input2_offset=-b.zp; p.output_offset=y.zp;
      p.left_shift=20;
      double m=2.0*(a.scale>b.scale?a.scale:b.scale);
      if(!(m<((1<<20)*double(y.scale)))) return "SUB multiplier out of range";
      QuantizeMultiplierSmallerThanOneExp(a.scale/m,&p.input1_multiplier,&p.input1_shift);
      QuantizeMultiplierSmallerThanOneExp(b.scale/m,&p.input2_multiplier,&p.input2_shift);
      QuantizeMultiplierSmallerThanOneExp(m/((1<<20)*double(y.scale)),&p.output_multiplier,&p.output_shift);
      p.quantized_activation_min=act==ActivationFunctionType_RELU ? y.zp : -128;
      p.quantized_activation_max=127;
    } else return "unsupported operator";
  }
  for(int idx:*g->outputs()){
    if(!valid(idx) || !tensors[idx].ram) return "output index";
    if(tensors[idx].n==200) prob=tensors+idx;
    if(tensors[idx].n==20) power=tensors+idx;
  }
  return prob && power && nsm==1 ? nullptr : "output shape";
}
static inline RuntimeShape dims(int m,int n) {
  int32_t d[]={m,n}; return RuntimeShape(2,d);
}
static void invoke(){
  for(int j=0;j<count;++j){
    const Step &s=steps[j]; auto &x=*s.x, &y=*s.y;
    if(s.op==BuiltinOperator_FULLY_CONNECTED){
      reference_integer_ops::FullyConnected(s.fc,dims(1,x.n),x.data(),dims(y.n,x.n),s.w->rom,
        RuntimeShape(1,y.n),s.bias,dims(1,y.n),y.ram);
    } else if(s.op==BuiltinOperator_SOFTMAX){
      reference_ops::Softmax(sm,dims(20,10),x.data(),dims(20,10),y.ram);
    } else {
      const auto &b=*s.w;
      if(x.n==y.n && b.n==y.n) reference_ops::SubElementwise(y.n,s.sub,x.data(),b.data(),y.ram);
      else for(int i=0;i<y.n;++i)
        reference_ops::SubElementwise(1,s.sub,x.data()+(x.n==1?0:i),b.data()+(b.n==1?0:i),y.ram+i);
    }
  }
}
}
