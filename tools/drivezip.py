import io,sys,json,struct,zlib,zipfile,urllib.request,re,os
def opener(fid):
    u=f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    r=urllib.request.urlopen(urllib.request.Request(u,headers={'Range':'bytes=0-0','User-Agent':'python'}),timeout=60)
    cr=r.headers.get('Content-Range'); r.read()
    if not cr: raise SystemExit('no range: '+str(r.headers.get('Content-Type')))
    return u,int(cr.split('/')[1])
class R(io.RawIOBase):
    def __init__(s,u,n): s.u,s.n,s.p=u,n,0
    def seekable(s): return True
    def readable(s): return True
    def seek(s,o,w=0):
        s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def tell(s): return s.p
    def readinto(s,b):
        if s.p>=s.n: return 0
        e=min(s.n,s.p+len(b))-1
        for t in range(4):
            try:
                d=urllib.request.urlopen(urllib.request.Request(s.u,headers={'Range':f'bytes={s.p}-{e}','User-Agent':'python'}),timeout=120).read(); break
            except Exception as ex:
                if t==3: raise
        b[:len(d)]=d; s.p+=len(d); return len(d)
def openzip(fid,buf=1<<20):
    u,n=opener(fid); return zipfile.ZipFile(io.BufferedReader(R(u,n),buf)),n
if __name__=='__main__':
    from collections import Counter
    for fid in sys.argv[1:]:
        z,n=openzip(fid); L=z.infolist(); print(fid,round(n/1e9,2),'GB',len(L))
        c=Counter(); s=Counter()
        for i in L:
            k=re.sub(r'.*_(\w+\.\w+)$',r'\1',i.filename); c[k]+=1; s[k]+=i.compress_size
        for k in c: print('  ',k,c[k],round(s[k]/1e6,1),'MB')
        print([i.filename for i in L[:9]])
