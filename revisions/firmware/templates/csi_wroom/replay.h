#pragma once
#include <string.h>
namespace replay {
constexpr uint32_t BAUD = 460800; // Match --baud if changed
constexpr uint32_t HELLO = 0xfffffffful;
static_assert(RA_N==20 && RA_K==10 && RA_HIDDEN==32 && RA_LAYERS==4 &&
              RA_INPUT_LEN==4410 && RA_E2E_SAMPLES==2 && sizeof(float)==4, "Wrong model");
alignas(16) static uint8_t arena[30720];
static float gain[RA_INPUT_LEN], pm[200];
static tflite::MicroInterpreter *net;
static TfLiteTensor *in, *prob, *power;
struct Reply {
  float raw[200], p[20], a[200], p0[20], a0[200];
  uint32_t before, after, noGuard, scaled;
};
static_assert(sizeof(Reply)==2576, "Reply layout");
static Reply out;
static char info[212] = "ERROR init";
static bool ready=false;
static uint32_t checksum(const void* data, size_t size) {
  const uint8_t* q=(const uint8_t*)data;
  uint32_t c=0xffffffffu;
  while(size--) {
    c ^= *q++;
    for(int j=0;j<8;j++) c=(c>>1)^((c&1u)?0xedb88320u:0u);
  }
  return ~c;
}
static void fail(const char* why) {
  ready=false; snprintf(info,sizeof(info),"ERROR %s",why);
}
static RaTensor view(TfLiteTensor* x) {
  return RaTensor{x->data.int8,nullptr,x->params.scale,x->params.zero_point};
}
static bool decide(const float* h) {
  ra_preprocess_int8(h,in->data.int8,in->params.scale,in->params.zero_point);
  if(net->Invoke()!=kTfLiteOk) return false;
  ra_decode(view(prob),view(power),out.raw);
  auto bs=[h](int k,int n){return h[ra_idx(k,n,RA_N)];};
  // Diagnostic without the 1e-5 guard, using the same INT8 inference.
  memcpy(pm,out.raw,sizeof(pm));
  out.before=ra_project_core(bs,pm,RA_I_THR);
  ra_finalize(pm,out.p0,out.a0);
  out.noGuard=ra_count_violations(h,out.p0,out.a0);
  // Deployed projection and conversion to total power and splitting ratios.
  memcpy(pm,out.raw,sizeof(pm));
  out.scaled=ra_project_core(bs,pm);
  ra_finalize(pm,out.p,out.a);
  out.after=ra_count_violations(h,out.p,out.a);
  return true;
}
static void begin() {
  Serial.setRxBufferSize(8192);
  Serial.begin(BAUD);
  Serial.setTimeout(1200);
  tflite::InitializeTarget();
  uint32_t id=checksum(g_model,g_model_len);
  if(g_model_len!=157648 || id!=0x84e26035u) return fail("wrong seed47 model");
  const auto* model=tflite::GetModel(g_model);
  if(!model || model->version()!=TFLITE_SCHEMA_VERSION) return fail("schema");
  static tflite::MicroMutableOpResolver<4> ops;
  if(ops.AddFullyConnected()!=kTfLiteOk || ops.AddReshape()!=kTfLiteOk ||
     ops.AddSoftmax()!=kTfLiteOk || ops.AddSub()!=kTfLiteOk) return fail("operators");
  static tflite::MicroInterpreter obj(model,ops,arena,sizeof(arena));
  net=&obj;
  if(net->AllocateTensors()!=kTfLiteOk || net->outputs_size()!=2) return fail("AllocateTensors");
  in=net->input(0);
  for(int i=0;i<2;i++){
    auto* o=net->output(i);
    if(!o || !o->dims) return fail("output");
    if(o->dims->size==3) prob=o; else power=o;
  }
  if(!in || !prob || !power || in->type!=kTfLiteInt8 || prob->type!=kTfLiteInt8 ||
     power->type!=kTfLiteInt8 || in->bytes!=4410 || prob->bytes!=200 || power->bytes!=20 ||
     !(in->params.scale>0) || RA_TX_MAX!=1.f || RA_I_THR!=3.981e-11f ||
     RA_I_TARGET!=3.98096035e-11f) return fail("tensor or system");
  float maxerr=0.f;
  for(int s=0;s<RA_E2E_SAMPLES;s++){
    if(!decide(ra_gain[s])) return fail("Invoke");
    for(int j=0;j<200;j++){
      float e=fabsf(pm[j]-ra_expected_pm[s][j]);
      if(!isfinite(e)) return fail("nonfinite self-test");
      if(e>maxerr) maxerr=e;
    }
  }
  if(maxerr>RA_PM_TOL) return fail("self-test PC mismatch");
  snprintf(info,sizeof(info),"OK WROOM1 %08lx %012llx %.9g %lu",
    (unsigned long)id,(unsigned long long)ESP.getEfuseMac(),(double)maxerr,(unsigned long)BAUD);
  ready=true;
}
static void sendPacket(uint32_t seq,const void* ptr,uint32_t len) {
  uint32_t hdr[]={seq,len,checksum(ptr,len)};
  Serial.write((const uint8_t*)"RSP1",4);
  Serial.write((const uint8_t*)hdr,sizeof(hdr));
  Serial.write((const uint8_t*)ptr,len);
}
static void errorPacket(uint32_t seq,const char* msg){sendPacket(seq,msg,strlen(msg));}
static void poll() {
  static unsigned pos=0;
  while(Serial.available()){
    int c=Serial.read();
    if(c=="CSI1"[pos]) ++pos; else pos=(c=='C');
    if(pos!=4) continue;
    pos=0;
    uint32_t hdr[3];
    if(Serial.readBytes((char*)hdr,sizeof(hdr))!=sizeof(hdr)) return;
    const uint32_t seq=hdr[0];
    if(seq==HELLO && hdr[1]==0 && hdr[2]==0){sendPacket(seq,info,strlen(info));return;}
    if(hdr[1]!=sizeof(gain) || seq>=1000) {errorPacket(seq,"BAD HEADER");return;}
    if(Serial.readBytes((char*)gain,sizeof(gain))!=sizeof(gain) ||
       checksum(gain,sizeof(gain))!=hdr[2]) {errorPacket(seq,"BAD DATA");return;}
    if(!ready){errorPacket(seq,info);return;}
    for(float v:gain) if(!isfinite(v) || v<0.f){errorPacket(seq,"BAD GAIN");return;}
    if(!decide(gain)){errorPacket(seq,"ERROR Invoke");return;}
    sendPacket(seq,&out,sizeof(out));
    return;
  }
  delay(1);
}
} // namespace replay
