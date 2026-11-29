"""Local-only HTTP interface and batch CLI; images are never persisted or sent externally."""
import argparse,csv,io,json,sys
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
from inference import REG,decode,predict,calculate

def process(files,models,truths=None,device=None):
    rows=[]; images=[]
    for name,data in files:
        try:
            im,h,partition=decode(data); images.append((name,im,h,partition))
        except Exception as e: rows.append({'filename':name,'error':str(e)})
    for model in models:
        for start in range(0,len(images),8):
            batch=images[start:start+8]
            try:
                predictions=predict([item[1] for item in batch],model,device)
                for (name,im,h,part),r in zip(batch,predictions):
                    r.update(filename=name,sha256=h,partition=part,truth=(truths or {}).get(name)); rows.append(r)
            except Exception as e:
                for name,im,h,part in batch: rows.append({'filename':name,'model':model,'error':str(e)})
    summaries={m:calculate([r for r in rows if r.get('model')==m and 'class' in r]) for m in models}
    return {'rows':rows,'metrics':summaries,'label_notice':'User-supplied labels are not independently verified.','models':{m:{k:v for k,v in REG[m].items() if k not in ('path',)} for m in models}}

def truth_csv(data):
    if not data: return {}
    rows=list(csv.DictReader(io.StringIO(data.decode('utf-8-sig')))); result={}
    for row in rows:
        name=row.get('filename',''); label=row.get('label','')
        if not name or label not in ('0','1') or name in result: raise ValueError('Labels CSV must contain unique filename,label rows with labels 0 or 1')
        result[name]=int(label)
    return result

class Handler(BaseHTTPRequestHandler):
    def send(self,code,body,kind='application/json'):
        self.send_response(code); self.send_header('Content-Type',kind); self.send_header('Content-Length',str(len(body))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path=='/': return self.send(200,Path(__file__).with_name('index.html').read_bytes(),'text/html; charset=utf-8')
        if self.path=='/api/models': return self.send(200,json.dumps(list(REG)).encode())
        return self.send(404,b'not found','text/plain')
    def do_POST(self):
        if self.path!='/api/predict': return self.send(404,b'not found','text/plain')
        try:
            size=int(self.headers.get('Content-Length','0'))
            if size<=0 or size>100*1024*1024: raise ValueError('Request exceeds 100 MB or is empty')
            raw=self.rfile.read(size); msg=BytesParser(policy=default).parsebytes(('Content-Type: '+self.headers['Content-Type']+'\r\nMIME-Version: 1.0\r\n\r\n').encode()+raw)
            if not msg.is_multipart(): raise ValueError('Expected multipart upload')
            files=[]; model=''; labels=b''
            for item in msg.iter_parts():
                field=item.get_param('name',header='content-disposition'); filename=item.get_filename(); data=item.get_payload(decode=True)
                if field=='images' and filename: files.append((filename.replace('\\','/').split('/')[-1],data))
                elif field=='labels' and filename: labels=data
                elif field=='model': model=data.decode('utf8')
            if not files or len(files)>500: raise ValueError('Select 1–500 images')
            if len({n for n,_ in files})!=len(files): raise ValueError('Image filenames must be unique')
            models=list(REG) if model=='ALL' else [model]
            if any(m not in REG for m in models): raise ValueError('Unknown model')
            self.send(200,json.dumps(process(files,models,truth_csv(labels))).encode())
        except Exception as e: self.send(400,json.dumps({'error':str(e)}).encode())

def main():
    p=argparse.ArgumentParser(); p.add_argument('--batch',help='Folder of images'); p.add_argument('--model',default='ALL'); p.add_argument('--labels',help='Optional CSV: filename,label'); p.add_argument('--output',help='New CSV output path'); p.add_argument('--port',type=int,default=8765); p.add_argument('--device',choices=['cpu','cuda']); a=p.parse_args()
    if not a.batch:
        print(f'Open http://127.0.0.1:{a.port}',flush=True); HTTPServer(('127.0.0.1',a.port),Handler).serve_forever(); return
    paths=[p for p in Path(a.batch).rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff')]
    if not paths: raise ValueError('No images found')
    if len({p.name for p in paths})!=len(paths): raise ValueError('Image filenames must be unique')
    models=list(REG) if a.model=='ALL' else [a.model]
    if any(m not in REG for m in models): raise ValueError('Unknown model')
    result=process([(p.name,p.read_bytes()) for p in paths],models,truth_csv(Path(a.labels).read_bytes()) if a.labels else None,a.device)
    print(json.dumps(result['metrics'],indent=2)); rows=result['rows']; fields=sorted({k for row in rows for k in row})
    if a.output:
        with open(a.output,'x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    else: print(json.dumps(rows,indent=2))
if __name__=='__main__': main()
