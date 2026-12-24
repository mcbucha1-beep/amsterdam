import json, os, subprocess, sys, urllib.parse, urllib.request
import cv2, numpy as np

J = [cv2.IMWRITE_JPEG_QUALITY, 90]
os.makedirs('img', exist_ok=True)

def photo(name, width):
    local = f'{name}.src.jpg'
    if not os.path.exists(local):
        u = 'https://commons.wikimedia.org/wiki/Special:Redirect/file/' + urllib.parse.quote(PHOTOS[name]) + f'?width={width}'
        r = urllib.request.Request(u, headers={'User-Agent': 'amsterdam-trip-page/1.0 (https://github.com/mcbucha1-beep/amsterdam)'})
        open(local, 'wb').write(urllib.request.urlopen(r, timeout=60).read())
    return cv2.imread(local)[..., ::-1].astype(np.float32) / 255

PHOTOS = {
    'canal': 'Lauriergracht canal and street seen from a Prinsengracht bridge, Amsterdam, Netherlands julesvernex2.jpg',
    'lodge': '2022 Train lodge van Kenor, Asd (1).jpg',
}

def save(name, a):
    cv2.imwrite(f'img/{name}.jpg', (np.clip(a, 0, 1)[..., ::-1] * 255).astype(np.uint8), J)

def blur(a, s):
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)

def canal():
    a = photo('canal', 1280)
    h, w = a.shape[:2]
    c = a[:, int(w * .055):int(w * .79)]
    H = int(c.shape[0] * 780 / c.shape[1])
    c = cv2.resize(c, (780, H))
    y = np.linspace(0, 1, H)[:, None, None]
    sky = np.clip((c.mean(-1, keepdims=True) - .2) / .24, 0, 1) * np.clip((.56 - y) / .1, 0, 1)
    top, mid, low = np.array([.4, .37, .6]), np.array([.86, .62, .62]), np.array([1.08, .72, .5])
    k, m = np.clip(y / .27, 0, 1), np.clip((y - .25) / .22, 0, 1)
    c = c * (1 - sky) + c * ((top * (1 - k) + mid * k) * (1 - m) + low * m) * sky
    c = np.clip(c * [1.05, .97, .9], 0, 1) ** 1.08
    out = np.vstack([c, c[::-1]])[:1688] if H < 1688 else c[:1688]
    out = out * (1 - .55 * np.clip((np.arange(1688) / 1688 - .55) / .45, 0, 1))[:, None, None]
    p = cv2.copyMakeBorder(out.astype(np.float32), 80, 80, 80, 80, cv2.BORDER_REFLECT)
    save('canal', blur(p, 17)[80:-80, 80:-80] * .86)

def lodge():
    a = photo('lodge', 1920)
    f = a.shape[1] / 1920
    c = a[int(403 * f):int(876 * f), int(1075 * f):int(1751 * f)]
    c = np.clip(cv2.resize(c, (1074, 751), interpolation=cv2.INTER_LANCZOS4), 0, 1)
    y = np.linspace(0, 1, 751)[:, None, None]
    l = c.mean(-1, keepdims=True)
    c = (np.clip(l + (c - l) * .86, 0, 1) * (np.array([.62, .5, .74]) * (1 - y) + np.array([.98, .72, .62]) * y)) ** 1.12
    sky = np.clip((c[..., 2:] - c[..., :1] - .18) / .2, 0, 1) * np.clip((.33 - y) / .08, 0, 1)
    sky = blur(sky[..., 0], 2)[..., None]
    save('lodge', c * (1 - sky) + np.clip(np.array([.62, .36, .44]) * (1 - y / .33) + np.array([.98, .55, .36]) * y / .33, 0, 1) * sky)

def stage():
    W, H = 780, 620
    rng = np.random.default_rng(8)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    n = sum(.55 ** i * cv2.resize(rng.random((int(H / 170 * 2 ** i) + 1, int(W / 330 * 2 ** i) + 1), dtype=np.float32), (W, H), interpolation=cv2.INTER_CUBIC) for i in range(5))
    hz = .35 + 1.1 * ((n - n.min()) / (n.max() - n.min())) ** 1.6
    im = np.zeros((H, W, 3), np.float32)
    A, B = np.array([1, .4, .1]), np.array([1, .62, .34])
    for sx, an, w, c, g in [(70, -.5, .06, A, .8), (180, -.3, .05, B, .9), (290, -.12, .055, A, 1), (390, .02, .07, B, 1.15), (490, .13, .055, A, 1), (600, .31, .05, B, .9), (710, .5, .06, A, .8), (235, .55, .03, A, .5), (545, -.55, .03, A, .5)]:
        dx, dy = x - sx, y - 26
        r, t = np.sqrt(dx * dx + dy * dy) + 6, np.arctan2(dx, dy) - an
        b = np.exp(-(t / w) ** 2) * .8 + np.exp(-(t / (w * 2.6)) ** 2) * .22
        im += (b * (dy > -4) * 150 / (r + 110) * hz * g)[..., None] * c * .85
        im += (np.exp(-(r / 7) ** 2) * 4 + np.exp(-r / 24) * .7 + np.exp(-r / 90) * .1)[..., None] * c * g
    im += (np.exp(-((y - H * 1.02) / 190) ** 2) * np.exp(-((x - 390) / 360) ** 2) * hz * .55)[..., None] * [1, .33, .09]
    im *= (1 - .35 * ((x - 390) / 390) ** 2)[..., None]
    im += blur(im, 26) * .35
    save('stage', (1 - np.exp(-im * 1.05)) ** (1 / 1.9))

def globe():
    js = "const t=require('topojson-client'),l=require('world-atlas/land-50m.json');console.log(JSON.stringify([t.feature(l,l.objects.land),require('all-the-cities').filter(c=>c.population>800).map(c=>[...c.loc.coordinates,c.population])]))"
    land, cit = json.loads(subprocess.check_output(['node', '-e', js], text=True))
    cit = np.array(cit)
    MW, MH = 8192, 4096
    mask = np.zeros((MH, MW), np.uint8)
    def P(r):
        r = np.array(r)
        return np.round(np.c_[(r[:, 0] + 180) / 360 * MW, (90 - r[:, 1]) / 180 * MH] * 16).astype(np.int32)
    for f in land.get('features', [land]):
        g = f['geometry']
        for p in g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]:
            cv2.fillPoly(mask, [P(r) for r in p], 255, cv2.LINE_AA, 4)
    def vec(lo, la):
        lo, la = np.radians(lo), np.radians(la)
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    a0, a1 = vec(-3.57, 40.47), vec(4.76, 52.31)
    unit = lambda v: v / np.linalg.norm(v)
    def render(name, w, h, cx, cy, R, S, tilt, bulge, lift):
        rng = np.random.default_rng(3)
        W, H = w * S, h * S
        if tilt:
            m = unit(a0 + a1)
            n = unit(np.array([0, 0, 1]) - m * m[2])
            br, th = np.radians(tilt)
            u = np.cos(th) * m + np.sin(th) * (n * np.cos(br) + np.cross(n, m) * np.sin(br))
            ey = unit(m - u * (m @ u))
        else:
            u = vec(.8, 46.6)
            ey = unit(np.array([0, 0, 1]) - u * u[2])
        ex = np.cross(ey, u)
        proj = lambda v: (cx * S + R * S * (v @ ex), cy * S - R * S * (v @ ey), v @ u)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        X, Y = (xx - cx * S) / (R * S), (cy * S - yy) / (R * S)
        r = np.sqrt(X * X + Y * Y)
        Z = np.sqrt(np.clip(1 - r * r, 0, 1))
        v = X[..., None] * ex + Y[..., None] * ey + Z[..., None] * u
        lo, la = np.degrees(np.arctan2(v[..., 1], v[..., 0])), np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1)))
        L = cv2.remap(mask, ((lo + 180) / 360 * MW).astype(np.float32), ((90 - la) / 180 * MH).astype(np.float32), cv2.INTER_LINEAR) / 255.
        ins = np.clip((1 - r) * R * S + .5, 0, 1)[..., None]
        im = (np.array([.0012, .0024, .006]) * (1 - L[..., None]) + np.array([.0055, .0075, .013]) * L[..., None]) * (.35 + .65 * Z)[..., None] * ins
        im += np.abs(L - blur(L, S * .7))[..., None] * .1 * np.array([.7, .85, 1.2]) * ins
        px, py, pz = proj(vec(cit[:, 0], cit[:, 1]))
        ok = (pz > .03) & (px > 2) & (px < W - 3) & (py > 2) & (py < H - 3)
        px, py, pz, pop = px[ok], py[ok], pz[ok], cit[ok, 2]
        i = np.repeat(np.arange(len(pop)), np.clip((pop / 9000) ** .62, 1, 130).astype(int))
        sp = (.18 + (pop[i] / 1e6) ** .42 * 2.1) * S * R / 520
        gx, gy = px[i] + rng.normal(size=len(i)) * sp, py[i] + rng.normal(size=len(i)) * sp * np.maximum(pz[i], .3)
        g = np.clip(pop[i] / 6000, .12, 1) * rng.uniform(.5, 1.2, len(i)) * np.clip(pz[i] * 2.2, 0, 1)
        ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
        fx, fy = gx - ix, gy - iy
        m = (ix >= 0) & (iy >= 0) & (ix < W - 1) & (iy < H - 1)
        lit = np.zeros((H, W), np.float32)
        for dx in (0, 1):
            for dy in (0, 1):
                np.add.at(lit, (iy[m] + dy, ix[m] + dx), (g * (fx if dx else 1 - fx) * (fy if dy else 1 - fy))[m])
        for s, k, c in [(.33, 1.15, [1, .66, .33]), (1.8, .75, [1, .47, .16]), (7, .45, [1, .4, .12])]:
            im += blur(lit, S * s)[..., None] * k * np.array(c)
        d = (r - 1) * R
        o, q = np.maximum(d, 0), np.minimum(d, 0)
        glow = np.where(d > 0, np.exp(-o / 5) * .42 + np.exp(-o / 20) * .1, np.exp(q / 8) * .34 + np.exp(q / 38) * .03)
        warm = np.exp(-((X - .02) * R / 150) ** 2)[..., None]
        im += glow[..., None] * (np.array([.1, .26, .62]) * (1 - warm) + np.array([1.1, .46, .14]) * warm)
        om, t = np.arccos(a0 @ a1), np.linspace(0, 1, 400)[:, None]
        c = (np.sin((1 - t) * om) * a0 + np.sin(t * om) * a1) / np.sin(om)
        c = c * (1 + lift * np.sin(np.pi * t)) - bulge * np.sin(np.pi * t) * ex
        x, y, _ = proj(c)
        ln = np.zeros((H, W), np.uint8)
        cv2.polylines(ln, [np.round(np.c_[x, y] * 16).astype(np.int32)], False, 255, int(S * 1.5 + .5), cv2.LINE_AA, 4)
        for e in (0, -1):
            cv2.circle(ln, (int(x[e] * 16), int(y[e] * 16)), int(3.1 * S * 16), 255, -1, cv2.LINE_AA, 4)
        ln = ln / 255.
        im = im * (1 - .75 * blur(ln, S * 2.5)[..., None]) + ln[..., None] * [1.6, 1.25, .9]
        im += blur(ln, S * 3)[..., None] * [1.5, .55, .14] + blur(ln, S * 11)[..., None] * [1.2, .4, .08] + [.0012, .0014, .0026]
        save(name, (1 - np.exp(-im * 1.7)) ** (1 / 2.2))
    render('route', 358, 218, 179, 900, 800, 3, (113, 64), 0, .055)
    render('map', 358, 330, 164, 196, 880, 2, None, .035, 0)

def clouds():
    open('c.c', 'w').write(CLOUD)
    subprocess.check_call('gcc -O3 -ffast-math -fopenmp c.c -o c -lm'.split())
    a = np.frombuffer(subprocess.check_output(['./c']), np.float32).reshape(552, 696, 3) * .6
    a = np.clip(a * (2.51 * a + .03) / (a * (2.43 * a + .59) + .14), 0, 1) ** (1 / 2.2)
    save('clouds', a)

CLOUD = r'''
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define N 128
#define W 696
#define H 552
static float A[N*N*N],B[N*N*N];
static unsigned hh(int x,int y,int z,int s){unsigned h=x*374761393u+y*668265263u+z*2147483647u+s*1274126177u;h=(h^(h>>13))*1274126177u;h=(h^(h>>16))*2246822519u;return h^(h>>15);}
static float r01(unsigned h){return (h&0xffffff)/16777216.f;}
static float mx(float a,float b,float t){return a+(b-a)*t;}
static float q5(float u){return u*u*u*(u*(u*6-15)+10);}
static float ss(float a,float b,float x){x=(x-a)/(b-a);x=x<0?0:x>1?1:x;return x*x*(3-2*x);}
static float vn(float x,float y,float z,int p,int s){int X=x,Y=y,Z=z;float u=q5(x-X),v=q5(y-Y),w=q5(z-Z),c[2];for(int k=0;k<2;k++){
#define G(i,j) r01(hh((X+i)%p,(Y+j)%p,(Z+k)%p,s))
c[k]=mx(mx(G(0,0),G(1,0),u),mx(G(0,1),G(1,1),u),v);}return mx(c[0],c[1],w);}
static float wo(float x,float y,float z,int p,int s){int X=x,Y=y,Z=z;float m=9;for(int k=-1;k<2;k++)for(int j=-1;j<2;j++)for(int i=-1;i<2;i++){unsigned h=hh((X+i+p)%p,(Y+j+p)%p,(Z+k+p)%p,s);float a=X+i+r01(h)-x,b=Y+j+r01(h*7919u^(h>>9))-y,c=Z+k+r01(h*104729u^(h>>7))-z;m=fminf(m,a*a+b*b+c*c);}return 1-fminf(1,sqrtf(m));}
static float T(const float*t,float x,float y,float z){x=(x-floorf(x))*N;y=(y-floorf(y))*N;z=(z-floorf(z))*N;int X=x,Y=y,Z=z;float u=x-X,v=y-Y,w=z-Z,c[2];for(int k=0;k<2;k++){int a=((Z+k)&127)*N*N;
#define Q(i,j) t[a+((Y+j)&127)*N+((X+i)&127)]
c[k]=mx(mx(Q(0,0),Q(1,0),u),mx(Q(0,1),Q(1,1),u),v);}return mx(c[0],c[1],w);}
static float den(float x,float y,float z,int fine){float h=z/2.2f;if(h<=0||h>=1)return 0;x+=5;y+=40;float top=.18f+.95f*ss(.42f,.72f,T(A,x/23,y/23,.37f));if(h>top)return 0;
float d=(T(A,x/6.3f,y/6.3f,z/6.3f)*.55f+T(B,x/5.1f,y/5.1f,z/5.1f)*.45f)*ss(0,.1f,h)*(1-ss(top*.45f,top,h))-.24f;if(d<=0)return 0;
if(fine)d-=(1-T(B,x/1.27f,y/1.27f,z/1.27f)*.6f-T(B,x/.47f,y/.47f,z/.47f)*.4f)*.3f*(1-fminf(1,d*1.7f));return d>0?d*9:0;}
int main(){
#pragma omp parallel for
for(int k=0;k<N;k++)for(int j=0;j<N;j++)for(int i=0;i<N;i++){float x=i/128.f,y=j/128.f,z=k/128.f,s=0,a=.5,n=0;for(int o=0,p=4;o<5;o++,p*=2){s+=a*vn(x*p,y*p,z*p,p,o);n+=a;a*=.5f;}A[(k*N+j)*N+i]=ss(.2f,.8f,s/n);B[(k*N+j)*N+i]=wo(x*4,y*4,z*4,4,11)*.55f+wo(x*9,y*9,z*9,9,12)*.3f+wo(x*19,y*19,z*19,19,13)*.15f;}
float*im=malloc(12*W*H),e=32*.0174533f,z=-50*.0174533f,S[3]={cosf(e)*sinf(z),cosf(e)*cosf(z),sinf(e)},sc[3]={8.2,7.9,7.4},ze[3]={.06,.2,.62},mi[3]={.22,.47,.92},hz[3]={.82,.94,1.05},am[3]={.5,.62,.82},f=.5f/tanf(27.5f*.0174533f);
#pragma omp parallel for schedule(dynamic,4)
for(int y=0;y<H;y++)for(int x=0;x<W;x++){float a=(x+.5f-W/2.f)/H,b=(.3f*H-y-.5f)/H,l=1/sqrtf(a*a+f*f+b*b),D[3]={a*l,f*l,b*l},mu=D[0]*S[0]+D[1]*S[1]+D[2]*S[2],h=fmaxf(0,D[2]),t1=1-expf(-h*6),t2=1-expf(-h*2.6f),O[3]={0},Tr=1,dp=0,dw=0;
if(D[2]<-.0005f){float t=.55f/-D[2],te=fminf(140,2.75f/-D[2]);t+=r01(hh(x,y,3,77))*(.05f+t*.004f);float p=.62f*.4816f/powf(1.5184f-1.44f*mu,1.5f)+.38f*.96f/powf(1.04f+.4f*mu,1.5f);p=.32f+.05f*fminf(p,4.2f);
for(int n=0;n<520&&t<te&&Tr>.01f;n++){float st=.045f+t*.0045f,X=D[0]*t,Y=D[1]*t,Z=2.75f+D[2]*t,d=den(X,Y,Z,1);if(d>0){float od=0,ls=.07f,lt=.04f;for(int q=0;q<7;q++){od+=den(X+S[0]*lt,Y+S[1]*lt,Z+S[2]*lt,q<3)*ls;lt+=ls;ls*=1.65f;}
float sh=(expf(-od*2.1f)*.75f+expf(-od*.55f)*.27f+expf(-od*.14f)*.07f)*p*(1-.55f*expf(-d*1.4f)),al=1-expf(-d*st*3.2f),k=Tr*al;for(int i=0;i<3;i++)O[i]+=k*(sc[i]*sh+am[i]*(.45f+.25f*Z));dp+=k*t;dw+=k;Tr*=1-al;t+=st;}else t+=st*1.7f;}}
float fg=dw>0?1-expf(-powf(dp/dw/55,1.5f)):0;for(int i=0;i<3;i++){float c=(hz[i]*(1-t1)+mi[i]*t1)*(1-t2)+ze[i]*t2;if(D[2]<0){float k=expf(D[2]*14);c=c*k+hz[i]*.85f*(1-k);}im[(y*W+x)*3+i]=O[i]*(1-fg)+hz[i]*fg*dw+c*Tr;}}
fwrite(im,12,W*H,stdout);}
'''

def preview():
    a = cv2.resize(cv2.imread('img/route.jpg'), (1200, 731), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite('img/preview.jpg', np.vstack([np.repeat(a[:1], 0, 0), a])[101:731], J)
    m = cv2.imread('img/map.jpg')
    cv2.imwrite('img/icon.jpg', cv2.resize(m[170:600, 125:555], (180, 180), interpolation=cv2.INTER_AREA), J)

for f in sys.argv[1:] or ['canal', 'lodge', 'stage', 'globe', 'clouds', 'preview']:
    globals()[f]()
    print('made', f)
