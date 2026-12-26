"""Mac client for Nano 33 BLE Sense / IoT wired replay. Handles both v2 and v3 firmware."""
from pathlib import Path
import argparse, csv, hashlib, json, struct, sys, time, zlib, zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent
BOARDS = {
    'ble': (2,'nano33_ble_sense',115200,'Chirale MicroInterpreter'),
    'iot': (3,'nano33_iot',115200,'Chirale INT8 static graph'),
}
TOTAL = 1000
THR = 3.981e-11
GUARD = 1e-5
HELLO = 0xffffffff
LENGTH = 2576
DATA_HASH = 'b97479770957cd9466f2b6a7d0e401cf785e3a994e2ec190742453737bde0e96'
MODEL_HASH = '232a0e802fb9cdc1781732e37f1495dd219a8721f0eac2f664e294ceee7e0696'
STAGES = ['before','guarded','no_guard']
HDR = struct.Struct('<4sIII')

def get_data():
    path=ROOT.parent/'measurements/source/strict_1000.npy'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DATA_HASH:
        raise ValueError('CSI file mismatch. Restore strict_1000.npy from the original ZIP.')
    h=np.load(path,allow_pickle=False)
    if h.shape!=(1000,10,21,21) or h.dtype!=np.dtype('<f4') or not np.isfinite(h).all():
        raise ValueError('Bad CSI file')
    return h

def frame(seq,data,magic=b'CSI1'):
    return HDR.pack(magic,seq,len(data),zlib.crc32(data))+data

def exact(port,n,deadline):
    buf=bytearray()
    while len(buf)<n:
        if time.monotonic()>deadline:
            raise TimeoutError('Serial timeout: check port, baud, board and Serial Monitor')
        buf.extend(port.read(n-len(buf)))
    return bytes(buf)

def packet(port,seq,data):
    request=frame(seq,data,b'CSI2')
    if seq!=HELLO and port.proto==2:
        # Installed CSI2 firmware still expects the complete channel frame.
        # Pace its USB writes, including the first header, without changing CRC.
        size,delay=((48,.0015),(32,.003),(24,.005))[port.pace]
        for at in range(0,len(request),size):
            block=request[at:at+size]
            if port.write(block)!=len(block): raise IOError('Short write')
            if at+size<len(request): time.sleep(delay)
    elif port.write(request)!=len(request):
        raise IOError('Short write')
    deadline=time.monotonic()+4
    hdr=exact(port,16,deadline)
    while hdr[:4]!=b'RSP2':
        hdr=hdr[1:]+exact(port,1,deadline)
    sid,n,crc=struct.unpack_from('<III',hdr,4)
    if sid!=seq or n>LENGTH: raise IOError('Wrong response header')
    msg=exact(port,n,deadline)
    if zlib.crc32(msg)!=crc: raise IOError('Response CRC mismatch')
    if seq==HELLO: expect=24
    elif port.proto==2: expect=LENGTH if seq%10==9 else 0
    elif seq>=1000000: expect=46
    else: expect=4 if seq%420==419 else 0
    if n!=expect:
        if msg.startswith(b'BAD '): raise IOError(msg.decode(errors='replace'))
        if msg.startswith(b'ERROR') or seq==HELLO: raise ValueError(msg.decode(errors='replace'))
        raise IOError('Unexpected response length '+str(n))
    return msg

def exchange(port,i,data):
    if len(data)!=17640: raise ValueError('Wrong sample size')
    for attempt in range(3):
        try:
            if port.proto==2:
                for k in range(10):
                    label=f'channel {k}'
                    msg=packet(port,i*10+k,data[k*1764:(k+1)*1764])
                return msg
            for j in range(420):
                label=f'channel {j//42} block {j%42}'
                msg=packet(port,i*420+j,data[j*42:(j+1)*42])
            wanted=struct.unpack('<I',msg)[0]
            pieces=[]
            for j in range(56):
                label=f'output block {j}'
                pieces.append(packet(port,1000000+56*i+j,b''))
            msg=b''.join(pieces)
            if len(msg)!=LENGTH or zlib.crc32(msg)!=wanted: raise IOError('Full output CRC mismatch')
            return msg
        except OSError as e:
            if attempt==2:
                if port.proto==2:
                    raise IOError(f'CSI2 {label}: {e}. Upload the new nano_{port.nano}_v3.ino, then run again.') from e
                raise IOError(f'CSI3 {label}: {e}. Retry with the same command.') from e
            print('Retry CSI',i,label,str(e),flush=True)
            if port.proto==2: port.pace=min(port.pace+1,2)
            time.sleep(1.8)
            port.reset_input_buffer()

def handshake(port,key,serial_id):
    board_id,name,baud,runtime=BOARDS[key]
    time.sleep(2.4)
    for attempt in range(2):
        try:
            port.reset_input_buffer()
            msg=packet(port,HELLO,b'')
            break
        except OSError:
            if attempt==1: raise
            print('HELLO retry. Check that nano_'+key+'_v3.ino is uploaded.',flush=True)
            time.sleep(1)
    version,bid,crc,speed,err,uid=struct.unpack('<IIIIfI',msg)
    if version not in (2,3) or bid!=board_id:
        which=next((b for b,x in BOARDS.items() if x[0]==bid),'unknown')
        raise ValueError('Wrong sketch. Expected '+key+', received '+which+'. No CSI sent.')
    if crc!=0x84e26035 or speed!=baud or not np.isfinite(err) or not 0<=err<=.0156861:
        raise ValueError('Model, speed or boot test mismatch')
    port.proto=version
    port.pace=0
    port.nano=key
    print('USB mode:', 'CSI3 acknowledged fragments' if version==3 else 'CSI2 paced writes',flush=True)
    identity=serial_id or 'unavailable'
    meta=dict(board=name,short_name=key,board_key=hashlib.sha256((key+identity).encode()).hexdigest()[:12],
              device_id_available=identity!='unavailable',runtime=runtime,
              model_sha256=MODEL_HASH,data_sha256=DATA_HASH,threshold_mW=THR,guard=GUARD,
              firmware=f'CSI{version}_'+key,test_seed=20270112,train_seed=47,baud=baud,boot_PC_max_dpm=err)
    print(f'{name} connected. Boot self-test PASS. max_dpm={err:.7g}',flush=True)
    return meta

def decode(body):
    if len(body)!=LENGTH: raise ValueError('Bad payload length')
    v=np.frombuffer(body,'<f4',640).astype(np.float64)
    counts=struct.unpack_from('<4I',body,2560)
    if (not np.isfinite(v).all() or v.min()<0 or v.max()>1.000001 or
        max(counts)>10 or counts[3]<counts[0]):
        raise ValueError('Invalid board values')
    p=v[200:220]; a=v[220:420].reshape(20,10)
    p0=v[420:440]; a0=v[440:].reshape(20,10)
    raw=v[:200].reshape(20,10)
    if raw.sum(axis=1).max()>1.00001: raise ValueError('Invalid raw power')
    return raw,p,a,p0,a0,counts

def analyze(h,body,index):
    raw,p,a,p0,a0,counts=decode(body)
    g=h.astype(np.float64)
    bs=g[:,:20,20].T
    post=p[:,None]*a
    plain=p0[:,None]*a0
    # Reference projection starts at the returned MCU raw allocation.
    # No desktop neural network is used in this comparison.
    ref=raw*np.minimum(1.,THR*(1-GUARD)/np.maximum((bs*raw).sum(0),1e-300))
    err=float(np.abs(ref-post).max())
    row={'sample_id':index,'max_abs_vs_float64_projection':err,
         'guarded_split_sum_err':float(np.abs(a.sum(1)-1).max()),
         'guarded_max_p':float(p.max()),'board_scaled_channels':counts[3]}
    ratios=[]
    for stage,w,n in zip(STAGES,(raw,post,plain),counts):
        r=(w*bs).sum(0)/THR
        ratios.append(r)
        row[stage+'_board_channels']=n
        row[stage+'_channels']=int((r>1.).sum())
        row[stage+'_max_ratio']=float(r.max())
        row[stage+'_max_excess_db']=float(10*np.log10(max(1.,r.max())))
        # Same power and noise in mW as the Strict benchmark.
        tx=np.column_stack([w.T,np.ones(10)])
        rx=tx[:,:,None]*g[:,:,:20]
        sig=np.diagonal(rx,axis1=1,axis2=2)
        denom=rx.sum(axis=1)-sig+THR
        row[stage+'_se']=float(np.log2(1+sig/denom).sum(0).mean())
    return row,np.array(ratios)

def put_csv(path,rows):
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    temp.replace(path)

def summarize(folder,h,bodies,meta):
    n=len(bodies)
    if not n: return
    rows,ratios=zip(*(analyze(h[i],b,i) for i,b in enumerate(bodies)))
    ratios=np.asarray(ratios)
    summaries=[]
    for j,stage in enumerate(STAGES):
        r=ratios[:,j,:]
        hits=r>1.
        exc=10*np.log10(r[hits])
        bc=np.array([row[stage+'_board_channels'] for row in rows])
        summary=dict(board=meta['board'],sample_count=n,complete=int(n==TOTAL),
                     N=20,K=10,H=32,train_seed=47,test_seed=20270112,
                     stage=stage,guard_fraction=[0,GUARD,0][j],
                     viol_samples=int(hits.any(1).sum()),viol_rate_pct=100*hits.any(1).mean(),
                     viol_channels=int(hits.sum()),viol_chan_pct=100*hits.mean(),
                     max_I_over_limit=r.max(),max_excess_db=exc.max() if exc.size else 0.,
                     p95_excess_db_on_violations=np.percentile(exc,95) if exc.size else '',
                     se_avg=np.mean([row[stage+'_se'] for row in rows]),
                     board_fp32_viol_rate_pct=100*(bc>0).mean(),
                     board_fp32_viol_chan_pct=10*bc.mean(),
                     count_disagreements=int((bc!=hits.sum(1)).sum()))
        summaries.append(summary)
        print(f"{stage:10} violations {summary['viol_samples']}/{n}  channels {hits.sum()}/{10*n}  max excess {summary['max_excess_db']:.9g} dB  SE {summary['se_avg']:.6f}")
    err=max(r['max_abs_vs_float64_projection'] for r in rows)
    serr=max(r['guarded_split_sum_err'] for r in rows)
    pmax=max(r['guarded_max_p'] for r in rows)
    print(f'Max |MCU - host projection| = {err:.5g}, max split sum error = {serr:.5g}, max p = {pmax:.8g}')
    flag=(summaries[1]['viol_channels']>0 or summaries[1]['board_fp32_viol_rate_pct']>0 or
          err>1e-5 or serr>1e-5 or pmax>1 or summaries[1]['se_avg']<=0)
    status='REVIEW' if flag else 'OK'
    print(('COMPLETE' if n==TOTAL else 'PARTIAL')+' '+status)
    dest=folder/('final' if n==TOTAL else 'preview')
    dest.mkdir(exist_ok=True)
    put_csv(dest/'summary.csv',summaries);put_csv(dest/'per_csi.csv',rows)
    vals=[decode(b) for b in bodies]
    np.savez_compressed(dest/'allocations.npz',sample_id=np.arange(n),raw=np.array([v[0] for v in vals],'<f4'),
        p=np.array([v[1] for v in vals],'<f4'),a=np.array([v[2] for v in vals],'<f4'),
        p_no_guard=np.array([v[3] for v in vals],'<f4'),a_no_guard=np.array([v[4] for v in vals],'<f4'),
        ratios=ratios,board_counts=np.array([v[5] for v in vals],'<u4'))
    report=dict(meta,stage_order=STAGES,board_count_order=STAGES+['scaled'],sample_count=n,
                max_abs_vs_float64_projection=err,max_split_sum_err=serr,max_p=pmax,
                status=status,main_verdict='host float64 on returned MCU outputs',protocol='wired replay')
    (dest/'metadata.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    result=folder/(meta["short_name"].upper()+f"_CSI_{n}.zip")
    with zipfile.ZipFile(result.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['summary.csv','per_csi.csv','metadata.json','allocations.npz']:
            z.write(dest/name,name)
    result.with_suffix('.tmp').replace(result)
    print('RESULT',result)

def load_progress(folder):
    data=(folder/'responses.bin').read_bytes() if (folder/'responses.bin').exists() else b''
    bodies=[]; size=16+LENGTH
    for pos in range(0,len(data)-size+1,size):
        tag,seq,nn,crc=HDR.unpack_from(data,pos)
        b=data[pos+16:pos+size]
        if (tag,seq,nn,crc)!=(b'RSP2',len(bodies),LENGTH,zlib.crc32(b)):
            raise ValueError('Corrupt progress file. Preserve folder, use --out for a new run.')
        bodies.append(b)
    if len(data)%size: print('Incomplete last packet will be retried.')
    return bodies

def run(port,h,folder,limit,meta):
    folder.mkdir(parents=True,exist_ok=True)
    mf=folder/'session.json'
    if mf.exists():
        if json.loads(mf.read_text())!=meta:
            raise ValueError('Previous session mismatch. Use --out with another folder.')
    else:
        if (folder/'responses.bin').exists(): raise ValueError('Missing session metadata')
        mf.write_text(json.dumps(meta,indent=2))
    bodies=load_progress(folder)
    if len(bodies)>limit: raise ValueError('Already past this count. Run without --count or change --out.')
    print(f'Start {len(bodies)}/{limit}',flush=True)
    start=time.monotonic(); initial=len(bodies)
    with (folder/'responses.bin').open('ab') as f:
        f.truncate(initial*(16+LENGTH))
        for i in range(initial,limit):
            b=exchange(port,i,h[i].tobytes())
            row,_=analyze(h[i],b,i)
            f.write(frame(i,b,b'RSP2')); f.flush(); bodies.append(b)
            if i<3 or (i+1)%20==0 or i+1==limit:
                dt=time.monotonic()-start
                print(f"{i+1}/{limit}   violating channels {row['before_channels']} -> {row['guarded_channels']}   ETA {(limit-i-1)*dt/(i+1-initial)/60:.1f} min",flush=True)
    summarize(folder,h,bodies,meta)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('board',choices=BOARDS,nargs='?')
    cli.add_argument('--list',action='store_true')
    cli.add_argument('--port')
    cli.add_argument('--count',type=int,default=5)
    cli.add_argument('--summarize',action='store_true')
    cli.add_argument('--version',type=int,choices=[2,3],default=3,help='firmware version for offline --summarize only')
    cli.add_argument('--out',type=Path,default=ROOT/'results')
    a=cli.parse_args()
    if not 1<=a.count<=TOTAL: cli.error('--count 1..1000')
    if not a.list and not a.board: cli.error('Specify ble or iot')
    if not a.list:
        folder=a.out/('v'+str(a.version))/a.board
        if a.summarize:
            meta=json.loads((folder/'session.json').read_text())
            if meta['data_sha256']!=DATA_HASH or meta['short_name']!=a.board or meta['model_sha256']!=MODEL_HASH:
                raise ValueError('Session mismatch')
            return summarize(folder,get_data(),load_progress(folder),meta)
    import serial
    from serial.tools import list_ports
    ports=[p for p in list_ports.comports() if sys.platform!='darwin' or p.device.startswith('/dev/cu.')]
    for p in ports: print(p.device,p.description,'location',p.location,flush=True)
    if a.list: return
    if a.port:
        choices=[p for p in ports if p.device==a.port]
    else:
        choices=[]
        for p in ports:
            path=p.device.lower()
            if 'usbmodem' in path or 'ttyacm' in path or p.vid in (0x2341,0x2a03):
                choices.append(p)
        if len(choices)>1:
            locations=set(p.location for p in choices)
            if len(locations)!=1 or None in locations or '' in locations:
                raise ValueError('Multiple devices. Specify --port /dev/cu.... as shown in Arduino IDE.')
        choices.sort(key=lambda p:('SLAB_USB' not in p.device,p.device))
    if not choices: raise ValueError('No matching port. Use --list, then --port /dev/cu....')
    h=get_data()
    for item in choices:
        meta=None
        print('Connecting',item.device,flush=True)
        try:
            p=serial.Serial(port=None,baudrate=BOARDS[a.board][2],timeout=.2,write_timeout=5)
            try:
                p.port=item.device
                p.dtr=True
                p.rts=False
                p.open()
                meta=handshake(p,a.board,item.serial_number)
                folder=a.out/('v'+str(p.proto))/a.board
                run(p,h,folder,a.count,meta)
                return
            finally:
                p.close()
        except OSError as exc:
            print('I/O error:',exc,flush=True)
            if meta is not None: raise
    raise IOError('Check the uploaded sketch, close the Serial Monitor and check the USB port.')

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('Stopped. Run the same command to resume.'); sys.exit(130)
    except (ValueError,IOError,ImportError) as ex: sys.exit('ERROR: '+str(ex))
