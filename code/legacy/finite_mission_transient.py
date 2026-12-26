"""Finite-guideway FE transient; no Floquet multipliers or ring recycling.

Euler--Bernoulli consistent-mass Hermite FE, discrete springs at L,
C_beam=zeta*K, simply supported distant ends. A moving-Mg reference is
advanced along the *same* finite mesh during a warm-up and the mission.
The electromagnetic flux variable j=I/Delta-a, a=sqrt(Mg/Cmag), permits
the exact pre-contact nonlinear equations to be stepped without division
by a shrinking gap. An implicit midpoint step is condensed to one scalar
Newton equation; a sparse constant beam factorization is reused.

No current/voltage limit or impact model is supplied. The first Delta=0
event terminates the physical trajectory. A numerical solver failure is
reported separately and is never labeled a physical collision.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse, csv, json, math, time
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from karel_fe_core import KarelParameters, beam_element_matrices, hermite_shape

ROOT = Path(__file__).resolve().parents[2]

@dataclass
class Mission:
    distance_m: float = 4000.0
    dt_s: float = 5e-4
    speed_ratio: float = 0.8
    kp: float = 5e7
    kd: float = 2e5
    R_ohm: float = 9.71
    # Nominal levitation gap (15 mm in the Karel parameter set).
    nominal_gap_m: float = 15e-3
    elements_per_span: int = 4
    start_buffer_spans: int = 64
    warmup_spans: int = 64
    end_buffer_spans: int = 64
    initial_z_m: float = 1e-5
    nonlinear: bool = True
    event_time_tolerance_s: float = 1e-8
    # Guard only; not a literature-based loss-of-levitation threshold.
    numerical_gap_guard_m: float = 1.0

class FiniteBeam:
    def __init__(self, p, nspans, ep):
        self.p=p; self.ne=nspans*ep; self.le=p.L/ep
        self.length=nspans*p.L; nf=2*(self.ne+1)
        me,ke=beam_element_matrices(p.EI,p.rhoA,self.le)
        ids=np.arange(self.ne)[:,None]*2+np.arange(4)[None,:]
        ii=np.broadcast_to(ids[:,:,None],(self.ne,4,4)).ravel()
        jj=np.broadcast_to(ids[:,None,:],(self.ne,4,4)).ravel()
        M=coo_matrix((np.tile(me.ravel(),self.ne),(ii,jj)),shape=(nf,nf)).tocsc()
        K=coo_matrix((np.tile(ke.ravel(),self.ne),(ii,jj)),shape=(nf,nf)).tocsc()
        sd=np.zeros(nf); sd[2*np.arange(0,self.ne+1,ep)]=p.ks
        K=K+diags(sd,format='csc')
        keep=np.ones(nf,dtype=bool); keep[[0,nf-2]]=False
        self.map=np.full(nf,-1,dtype=int); self.map[keep]=np.arange(keep.sum())
        self.M=M[keep][:,keep].tocsc(); self.K=K[keep][:,keep].tocsc()
        self.C=p.zeta*self.K; self.n=self.M.shape[0]
        self.factors={}

    def contact(self,x,V):
        if not 0 <= x <= self.length: raise ValueError('Contact left finite guideway')
        e=min(int(x/self.le),self.ne-1); xi=(x-e*self.le)/self.le
        n,nd=hermite_shape(xi,self.le); ix=self.map[2*e+np.arange(4)]
        ok=ix>=0
        return ix[ok],n[ok],V*nd[ok]

    def factor(self,h):
        # Keep fixed-dt and one endpoint factor, not every event bisection LU.
        key=float(h)
        if key not in self.factors:
            lu=splu(self.M+h/2*self.C+h*h/4*self.K)
            if len(self.factors)<4: self.factors[key]=lu
            return lu
        return self.factors[key]

    def reference_step(self,qr,vr,x,h,V):
        ix,N,Nd=self.contact(x+V*h/2,V)
        rhs=self.M@vr-h/2*(self.K@qr)
        rhs[ix]+=h/2*self.p.M*self.p.g*N
        vm=self.factor(h).solve(rhs); qm=qr+h/2*vm
        return qr+h*vm,2*vm-vr,qm,ix,N,Nd


def step(beam,p,cfg,state,x,h,V,zss):
    qr,vr,q,v,z,vz,j=state
    qr1,vr1,qmr,ix,N,Nd=beam.reference_step(qr,vr,x,h,V)
    ds=zss-N@qmr[ix]
    if ds<=0: raise ArithmeticError('Nonpositive reference gap')
    rhs=np.empty((beam.n,2))
    rhs[:,0]=beam.M@v-h/2*(beam.K@q)
    rhs[:,1]=0; rhs[ix,1]=h/2*N
    sol=beam.factor(h).solve(rhs); vm0=sol[:,0]; u=sol[:,1]
    qmid0=q+h/2*vm0
    delta0=z+h/2*vz-N@qmid0[ix]
    rate0=vz-N@vm0[ix]-Nd@qmid0[ix]
    deltaF=-h*h/(4*p.M)-h/2*(N@u[ix])
    rateF=-h/(2*p.M)-(N+h/2*Nd)@u[ix]
    a=math.sqrt(p.M*p.g/p.Cmag); A=cfg.kp-p.R*a
    b=2*p.Cmag*a; hc=h/(4*p.Cmag)
    jm=(j+hc*(A*delta0+cfg.kd*rate0))/(1+hc*(p.R*ds-b*(A*deltaF+cfg.kd*rateF)))
    niter=0; normalized_residual=0.0
    if cfg.nonlinear:
        def residual(jj):
            F=b*jj+p.Cmag*jj*jj
            de=delta0+deltaF*F; rate=rate0+rateF*F
            res=jj-j-hc*(A*de+cfg.kd*rate-p.R*(ds+de)*jj)
            derF=b+2*p.Cmag*jj
            jac=1-hc*((A*deltaF+cfg.kd*rateF)*derF-p.R*(ds+de+deltaF*derF*jj))
            return res,jac
        for niter in range(30):
            res,jac=residual(jm)
            normalized_residual=abs(res)/(1+abs(j)+abs(jm))
            if normalized_residual<1e-11: break
            if not np.isfinite(jac) or abs(jac)<1e-14: raise ArithmeticError('Newton Jacobian')
            dj=res/jac; scale=1.0
            while scale>1/1024 and abs(residual(jm-scale*dj)[0])>abs(res): scale*=.5
            jm-=scale*dj
        else: raise ArithmeticError('Newton did not converge; numerical failure')
        F=b*jm+p.Cmag*jm*jm
    else: F=b*jm
    vm=vm0+u*F; vzm=vz-h/(2*p.M)*F
    nxt=(qr1,vr1,q+h*vm,2*vm-v,z+h*vzm,2*vzm-vz,2*jm-j)
    if not all(np.all(np.isfinite(y)) for y in nxt): raise ArithmeticError('Nonfinite state')
    return nxt,niter,normalized_residual


def observe(beam,p,cfg,state,x,V,zss,t):
    qr,vr,q,v,z,vz,j=state; ix,N,Nd=beam.contact(x,V)
    ds=zss-N@qr[ix]; de=z-N@q[ix]; rate=vz-N@v[ix]-Nd@q[ix]
    gap=ds+de; a=math.sqrt(p.M*p.g/p.Cmag)
    current=(a+j)*gap if cfg.nonlinear else a*gap+j*ds
    force=p.Cmag*(a+j)**2 if cfg.nonlinear else p.M*p.g+2*p.Cmag*a*j
    return dict(time_s=t,distance_m=V*t,gap_m=gap,reference_gap_m=ds,
                gap_perturbation_m=de,z_perturbation_m=z,current_A=current,
                voltage_V=p.R*a*ds+cfg.kp*de+cfg.kd*rate,
                force_N=force,flux_ratio_perturbation_A_per_m=j)


def simulate(cfg: Mission, out: Path):
    t_wall=time.perf_counter(); p=KarelParameters(R=cfg.R_ohm, gap=cfg.nominal_gap_m)
    V=cfg.speed_ratio*p.Vc_winkler; T=p.L/V
    mission_time=cfg.distance_m/V
    ns=cfg.start_buffer_spans+cfg.warmup_spans+math.ceil(cfg.distance_m/p.L)+cfg.end_buffer_spans
    beam=FiniteBeam(p,ns,cfg.elements_per_span)
    qr=np.zeros(beam.n); vr=qr.copy()
    xstart=cfg.start_buffer_spans*p.L
    warm_time=cfg.warmup_spans*T; tw=0.; warm=[]
    while tw<warm_time-1e-13:
        h=min(cfg.dt_s,warm_time-tw)
        qr,vr,_,_,_,_=beam.reference_step(qr,vr,xstart+V*tw,h,V)
        tw+=h
        if tw>warm_time-3*T:
            ix,N,_=beam.contact(xstart+V*tw,V)
            warm.append((tw,N@qr[ix]))
    warm=np.array(warm)
    phases=np.linspace(0,1,257)
    last=np.interp(warm_time-T+phases*T,warm[:,0],warm[:,1])
    prev=np.interp(warm_time-2*T+phases*T,warm[:,0],warm[:,1])
    zss=p.gap+float(np.trapezoid(last,phases))
    ref_res=float(np.max(abs(last-prev)))
    x0=xstart+cfg.warmup_spans*p.L
    # Balanced-force displacement perturbation: j(0)=0 => F(0)=Mg.
    # I(0)=a*Delta(0), so both gap and current initialization are explicit.
    state=(qr,vr,np.zeros(beam.n),np.zeros(beam.n),cfg.initial_z_m,0.,0.)
    t=0.; rows=[observe(beam,p,cfg,state,x0,V,zss,t)]
    status='mission_completed_no_contact'; maxres=0.; maxiter=0; event_bracket=None
    max_step_retries=0
    while t<mission_time-1e-13:
        h=min(cfg.dt_s,mission_time-t); x=x0+V*t
        # The nonlinear flux Newton solve can become stiff close to contact.
        # Retry the same state with a halved step before declaring a numerical
        # failure; the accepted h is then used for both time and event tests.
        requested_h=h; retries=0; last_error=None
        while True:
            try:
                nxt,nit,res=step(beam,p,cfg,state,x,h,V,zss)
                obs=observe(beam,p,cfg,nxt,x+V*h,V,zss,t+h)
                break
            except ArithmeticError as exc:
                last_error=str(exc); retries+=1; h*=0.5
                if retries>5 or h<max(1e-8, requested_h/64):
                    status='numerical_failure'; error=last_error; break
        if status=='numerical_failure': break
        max_step_retries=max(max_step_retries,retries)
        maxres=max(maxres,res); maxiter=max(maxiter,nit)
        if obs['gap_m']<=0:
            # Reintegrate partial steps to localize first sampled zero crossing.
            lo=0.; hi=h
            while hi-lo>cfg.event_time_tolerance_s:
                mid=(lo+hi)/2
                nm,_,_=step(beam,p,cfg,state,x,mid,V,zss)
                om=observe(beam,p,cfg,nm,x+V*mid,V,zss,t+mid)
                if om['gap_m']<=0: hi=mid
                else: lo=mid
            nxt,_,_=step(beam,p,cfg,state,x,hi,V,zss)
            obs=observe(beam,p,cfg,nxt,x+V*hi,V,zss,t+hi)
            event_bracket=[t+lo,t+hi]; rows.append(obs)
            t+=hi; state=nxt; status='gap_zero_contact'; break
        if obs['gap_m']>=cfg.numerical_gap_guard_m:
            rows.append(obs);t+=h;state=nxt;status='gap_guard_model_applicability_stop';break
        t+=h;state=nxt;rows.append(obs)
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with out.with_name(out.stem+'_warmup.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['warmup_time_s','contact_deflection_m']);w.writerows(warm)
    amp=np.array([abs(r['gap_perturbation_m']) for r in rows])
    levels={}
    for fac in [2,10,100]:
        ii=np.flatnonzero(amp>=fac*abs(cfg.initial_z_m)) if cfg.initial_z_m!=0 else []
        levels[str(fac)+'x_initial']={'time_s':rows[ii[0]]['time_s'],'distance_m':rows[ii[0]]['distance_m']} if len(ii) else None
    meta=dict(config=asdict(cfg),method='finite_guideway_FE_implicit_midpoint',
              electromagnetic_model='exact_nonlinear_pre_contact' if cfg.nonlinear else 'linearized',
              status=status,parameters=asdict(p),V_mps=V,T_s=T,
              planned_distance_m=cfg.distance_m,planned_time_s=mission_time,
              computed_time_s=t,computed_distance_m=V*t,n_records=len(rows),
              beam_length_m=beam.length,beam_dofs=beam.n,
              mission_start_absolute_x_m=x0,end_buffer_m=beam.length-(x0+cfg.distance_m),
              warmup_distance_m=cfg.warmup_spans*p.L,
              warmup_last_two_periods_max_difference_m=ref_res,
              warmup_residual_over_nominal_gap=ref_res/p.gap,
              mean_reference_gap_m=p.gap,zss_m=zss,
              min_gap_m=min(r['gap_m'] for r in rows),max_gap_m=max(r['gap_m'] for r in rows),
              max_abs_voltage_V=max(abs(r['voltage_V']) for r in rows),
              max_abs_current_A=max(abs(r['current_A']) for r in rows),
              max_newton_iterations=maxiter,max_normalized_newton_residual=maxres,
              max_step_retries=max_step_retries,
              contact_time_bracket_s=event_bracket,amplification_crossings=levels,
              runtime_s=time.perf_counter()-t_wall,
              initial_condition='z_tr=10 micrometres by default, q_tr=v_tr=z_dot=j=0; I=a*Delta; F=Mg',
              caveats=['Ideal unlimited voltage/current; no impact dynamics.',
                       'Zero gap is geometric contact in the point-mass model, not a certified hardware failure threshold.',
                       'Reference obtained from continuously traveling Mg on a finite beam; no periodic reset or copied final sample.',
                       'Failure time is conditional on initial amplitude, phase and nonlinear model; not determined solely by Kp,Kd.'])
    if status=='numerical_failure': meta['error']=error
    out.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps({'kp':cfg.kp,'kd':cfg.kd,'status':meta['status'],
                      'computed_time_s':meta['computed_time_s'],
                      'computed_distance_m':meta['computed_distance_m'],
                      'min_gap_m':meta['min_gap_m'],'max_gap_m':meta['max_gap_m'],
                      'warmup_last_two_periods_max_difference_m':meta['warmup_last_two_periods_max_difference_m'],
                      'runtime_s':meta['runtime_s']},indent=2),flush=True)
    return meta

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dt',type=float,default=5e-4)
    ap.add_argument('--distance',type=float,default=4000);ap.add_argument('--elements',type=int,default=4)
    ap.add_argument('--warmup-spans',type=int,default=64);ap.add_argument('--buffer-spans',type=int,default=64)
    ap.add_argument('--initial-z',type=float,default=1e-5);ap.add_argument('--linear',action='store_true')
    # None means: use the values in Mission above. This prevents an argparse
    # default from silently overriding a changed Mission.kp/Mission.kd.
    ap.add_argument('--kp',type=float,default=None);ap.add_argument('--kd',type=float,default=None)
    ap.add_argument('--gap',type=float,default=15e-3,help='nominal gap in m (Karel: 15 mm)')
    ap.add_argument('--output',default=str(ROOT/'Validation'/'FEM'/'Mission4km'/'outside_dt500us_e4.csv'))
    a=ap.parse_args();base=Mission();simulate(Mission(distance_m=a.distance,dt_s=a.dt,elements_per_span=a.elements,
        initial_z_m=a.initial_z,nonlinear=not a.linear,kp=base.kp if a.kp is None else a.kp,
        kd=base.kd if a.kd is None else a.kd,nominal_gap_m=a.gap,
        warmup_spans=a.warmup_spans,start_buffer_spans=a.buffer_spans,end_buffer_spans=a.buffer_spans),Path(a.output))
