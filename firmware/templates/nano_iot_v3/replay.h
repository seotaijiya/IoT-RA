#pragma once
#include <string.h>
namespace csi_test {
static_assert(RA_N==20 && RA_K==10 && RA_HIDDEN==32 && RA_LAYERS==4 &&
    RA_INPUT_LEN==4410 && RA_E2E_SAMPLES==2 && sizeof(float)==4, "H32 Strict export expected");
constexpr uint32_t kSpeed = REPLAY_BOARD==1 ? 460800u : 115200u;
constexpr uint32_t kHello = 0xffffffffu;
struct Reply {
  float raw[200], p[20], a[200], p0[20], a0[200];
  uint32_t before, after, noGuard, scaled;
};
struct Hello {
  uint32_t version, board, modelCRC, baud;
  float maxerr;
  uint32_t key;
};
static_assert(sizeof(Reply)==2576 && sizeof(Hello)==24, "Wire layout");
static Hello hello={3,REPLAY_BOARD,0,kSpeed,0.f,0};
static const char *failure="ERROR init";
static Reply out;
static float channel[441], gbs[200], pm[200];
static int8_t *inputQ;
static RaTensor probView, powerView;
static uint32_t expected=kHello;
#if REPLAY_BOARD!=3
alignas(16) static uint8_t arena[30720];
static tflite::MicroInterpreter *net;
#endif
static uint32_t checksum(const void* data, size_t size) {
  const uint8_t* q=(const uint8_t*)data;
  uint32_t c=0xffffffffu;
  while(size--) {
    c^=*q++;
    for(int j=0;j<8;j++) c=(c>>1)^((c&1u)?0xedb88320u:0u);
  }
  return ~c;
}
static const char* initModel(){
  hello.modelCRC=checksum(g_model,g_model_len);
  if(g_model_len!=157648 || hello.modelCRC!=0x84e26035u) return "ERROR model CRC";
  if(RA_TX_MAX!=1.f || RA_CUE_POWER!=1.f || RA_I_THR!=3.981e-11f ||
     RA_NOISE!=3.981e-11f || RA_I_TARGET!=3.98096035e-11f) return "ERROR configuration";
#if REPLAY_BOARD==3
  const char *err=student::prepare();
  if(err) return err;
  inputQ=student::input->ram;
  if(student::input->zp!=RA_IN_ZP || student::input->scale!=RA_IN_SCALE) return "ERROR input quantization";
  probView=RaTensor{student::prob->ram,nullptr,student::prob->scale,student::prob->zp};
  powerView=RaTensor{student::power->ram,nullptr,student::power->scale,student::power->zp};
#else
#if REPLAY_BOARD==1
  tflite::InitializeTarget();
  const uint64_t uid=ESP.getEfuseMac();
  hello.key=checksum(&uid,sizeof(uid));
#endif
  const auto* model=tflite::GetModel(g_model);
  if(!model || model->version()!=TFLITE_SCHEMA_VERSION) return "ERROR schema";
  static tflite::MicroMutableOpResolver<4> ops;
  if(ops.AddFullyConnected()!=kTfLiteOk || ops.AddReshape()!=kTfLiteOk ||
     ops.AddSoftmax()!=kTfLiteOk || ops.AddSub()!=kTfLiteOk) return "ERROR operators";
  static tflite::MicroInterpreter obj(model,ops,arena,sizeof(arena));
  net=&obj;
  if(net->AllocateTensors()!=kTfLiteOk || net->outputs_size()!=2) return "ERROR AllocateTensors";
  auto *in=net->input(0);
  TfLiteTensor *prob=nullptr, *power=nullptr;
  for(int i=0;i<2;i++){
    auto* t=net->output(i);
    if(!t || !t->dims) return "ERROR output";
    if(t->dims->size==3) prob=t; else power=t;
  }
  if(!in || !prob || !power || in->type!=kTfLiteInt8 || prob->type!=kTfLiteInt8 ||
     power->type!=kTfLiteInt8 || in->bytes!=4410 || prob->bytes!=200 || power->bytes!=20 ||
     in->params.scale!=RA_IN_SCALE || in->params.zero_point!=RA_IN_ZP) return "ERROR tensors";
  inputQ=in->data.int8;
  probView=RaTensor{prob->data.int8,nullptr,prob->params.scale,prob->params.zero_point};
  powerView=RaTensor{power->data.int8,nullptr,power->params.scale,power->params.zero_point};
#endif
  return nullptr;
}
static void prepareChannel(int k,const float* h){
  ra_preprocess_channel(h,inputQ+k*441,RA_IN_SCALE,RA_IN_ZP);
  for(int n=0;n<20;n++) gbs[k*20+n]=h[n*21+20];
}
static bool decide(){
#if REPLAY_BOARD==3
  student::invoke();
#else
  if(net->Invoke()!=kTfLiteOk) return false;
#endif
  ra_decode(probView,powerView,out.raw);
  auto bs=[](int k,int n){return gbs[k*20+n];};
  memcpy(pm,out.raw,sizeof(pm));
  out.before=ra_project_core(bs,pm,RA_I_THR);
  ra_finalize(pm,out.p0,out.a0);
  out.noGuard=ra_count_violations(gbs,out.p0,out.a0);
  memcpy(pm,out.raw,sizeof(pm));
  out.scaled=ra_project_core(bs,pm);
  ra_finalize(pm,out.p,out.a);
  out.after=ra_count_violations(gbs,out.p,out.a);
  return true;
}
static void begin(){
#if REPLAY_BOARD==1
  Serial.setRxBufferSize(8192);
#endif
  Serial.begin(kSpeed);
  Serial.setTimeout(1500);
  failure=initModel();
  if(failure) return;
  for(int s=0;s<2;s++){
    for(int k=0;k<10;k++) prepareChannel(k,ra_gain[s]+k*441);
    if(!decide()){failure="ERROR self-test Invoke";return;}
    for(int j=0;j<200;j++){
      const float e=fabsf(pm[j]-ra_expected_pm[s][j]);
      if(!isfinite(e) || e>RA_PM_TOL){failure="ERROR self-test PC mismatch";return;}
      if(e>hello.maxerr) hello.maxerr=e;
    }
  }
}
// Same HELLO request as v2. Each v3 USB message fits in <=62 bytes.
// Data: 42 fragments x 42 bytes/channel. Request each slice of the reply separately.
static_assert(sizeof(channel)==42*42 && sizeof(out)==56*46,"Wire dimensions");
static uint32_t haveReply=kHello;
static void sendPacket(uint32_t seq,const void* ptr,uint32_t len){
  uint8_t data[62];
  const uint32_t hdr[]={0x32505352u,seq,len,checksum(ptr,len)};
  if(len>46)return;
  memcpy(data,hdr,16);
  if(len)memcpy(data+16,ptr,len);
  size_t at=0;
  while(at<16+len){
    size_t n=Serial.write(data+at,16+len-at);
    if(!n || n>16+len-at)return;
    at+=n;
  }
}
static void errorPacket(uint32_t seq,const char* msg){
  expected=kHello; haveReply=kHello;
  size_t n=strlen(msg);
  sendPacket(seq,msg,n>45?45:n);
}
static size_t readExact(void *dst,size_t n){
  auto p=(uint8_t*)dst;
  const uint32_t start=millis();
  size_t j=0;
  while(j<n){
    int c=Serial.available()?Serial.read():-1;
    if(c>=0){p[j++]=(uint8_t)c;continue;}
    if((uint32_t)(millis()-start)>800u) break;
    delay(1);
  }
  return j;
}
static void poll(){
  static int pos=0;
  if(!Serial.available()){delayMicroseconds(40);return;}
  int c=Serial.read();
  if(c=="CSI2"[pos]) ++pos; else pos=(c=='C');
  if(pos!=4) return;
  pos=0;
  uint32_t hdr[3];
  if(readExact(hdr,sizeof(hdr))!=sizeof(hdr)){expected=kHello;return;}
  const uint32_t seq=hdr[0];
  if(seq==kHello && hdr[1]==0 && hdr[2]==0){
    expected=kHello;haveReply=kHello;
    if(failure)errorPacket(seq,failure);else sendPacket(seq,&hello,sizeof(hello));
    return;
  }
  if(failure){errorPacket(seq,failure);return;}
  if(seq>=1000000u && seq<1056000u && hdr[1]==0 && hdr[2]==0){
    uint32_t ix=seq-1000000u;
    if(ix/56u!=haveReply){errorPacket(seq,"BAD REPLY INDEX");return;}
    sendPacket(seq,((const uint8_t*)&out)+(ix%56u)*46u,46);
    return;
  }
  if(hdr[1]!=42 || seq>=420000u){errorPacket(seq,"BAD HEADER");return;}
  const uint32_t f=seq%42u;
  int k=(seq/42u)%10u;
  uint8_t* dst=((uint8_t*)channel)+42u*f;
  const size_t got=readExact(dst,42);
  if(got!=42){
    char msg[]="BAD LENGTH 00/42";
    msg[11]='0'+got/10;msg[12]='0'+got%10;
    errorPacket(seq,msg);return;
  }
  if(checksum(dst,42)!=hdr[2]){errorPacket(seq,"BAD CRC");return;}
  if(seq%420u && seq!=expected){errorPacket(seq,"BAD ORDER");return;}
  haveReply=kHello;
  expected=seq+1;
  if(f==41){
    for(float v:channel)if(!isfinite(v)||v<0.f){errorPacket(seq,"ERROR gain");return;}
    prepareChannel(k,channel);
    if(k==9){
      expected=kHello;
      if(!decide()){errorPacket(seq,"ERROR Invoke");return;}
      haveReply=seq/420u;
      // Also check the complete reassembled response on the host.
      const uint32_t crc=checksum(&out,sizeof(out));
      sendPacket(seq,&crc,4);return;
    }
  }
  sendPacket(seq,nullptr,0);
}
} // namespace csi_test
