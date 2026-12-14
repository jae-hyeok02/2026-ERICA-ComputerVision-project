"""imanlab strawberry-pp-w-r RGB-D 사진 받기 (13주차 깊이·새 사진 평가용). CC-BY-NC-SA — 받은 사진은 git 에 올리지 않는다.

  python tools/get_imanlab_rgbd.py dataset/imanlab_rgbd/data     # dataset/imanlab_rgbd/ann.zip(라벨, github imanlab/strawberry-pp-w-r-dataset) 이 먼저 있어야 한다
  python tools/get_imanlab_rgbd.py dataset/imanlab_rgbd/data 3    # 폴더 3 만 받기 (여러 개 동시에 돌려 빠르게). 앞 폴더의 무작위 뽑기는 그대로 재현해 같은 사진을 고른다
  ann.zip = 저장소 zip 안의 annotations/dyson_annotations.zip
"""
import sys,os,re,json,zipfile,random,io
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import drivezip as D  # noqa: E402  (tools/drivezip.py)
out=sys.argv[1]; os.makedirs(out,exist_ok=True)
ann=zipfile.ZipFile(os.path.join(os.path.dirname(out),'ann.zip'))
A={}
for n in ann.namelist():
    m=re.search(r'dyson_annotations/(\d)/([^/]+)/(.+)_keypoint\.json$',n)
    if m and 'MACOSX' not in n: A.setdefault((m[1],m[2]),[]).append((m[3],n))
only=sys.argv[2] if len(sys.argv)>2 else '134'
rnd=random.Random(0); got=0
for z,fid in (('1','1cpEsVy3V2vHStH79uIve2ZGTrP8WcvsN'),('3','1MHR0QRn1FzPwjwzAKquCQMlXor0J1yEe'),('4','1hi1JDlk8aP-OKID4pkHowdLugUzmG88F')):
    ks=sorted(k for k in A if k[0]==z)
    if z not in only:                       # 받지 않는 폴더도 섞기는 똑같이 해서 뒤 폴더의 뽑기가 같게
        for k in ks: rnd.shuffle(sorted(A[k]))
        continue
    zz,_=D.openzip(fid,300000); names=set(zz.namelist())
    for i,k in enumerate(ks):
        c=sorted(A[k]); rnd.shuffle(c)
        for stem,jn in c:
            base=f'{z}/{k[1]}/{stem}'
            if base+'_rgb.png' in names and base+'_rdepth.npy' in names:
                o=os.path.join(out,f'{z}_{k[1]}_{stem}')
                if not os.path.exists(o+'_rdepth.npy'):
                    for s in ('_rgb.png','_rdepth.npy'): open(o+s,'wb').write(zz.read(base+s))
                    open(o+'.json','wb').write(ann.read(jn))
                    if z in '134' and i in (0,10) and base+'_pc.ply' in names: open(o+'_pc.ply','wb').write(zz.read(base+'_pc.ply'))
                got+=1; break
    print(z,len(ks),got,flush=True)
