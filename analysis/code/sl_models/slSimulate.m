function W = slSimulate(model, par, drive, N, fs, theta0)
% slSimulate simulate the dimensionless SL model for MANY parameter sets at
% once.
% 
% W = slSimulate(model, par, drive, N, fs, theta0)
% model: 'env' | 'peakrate' | 'reset'
% par: struct with column vectors (P x 1): f_nat (Hz), lambda (1/s), kappa
% drive: struct from slMakeDrive: .cont (N x 1 or []), .evIdx, .evW (event
%           sample indices (1-based) and weights)
% N, fs: number of samples, sampling rate (Hz)
% theta0: initial phase of w at sample 1
% Returns
%  W: N x P complex. W(n,p)=w(t_n) for parameter set p, t_n = (n-1)/fs
% 
% Equation (limit-cycle radius = 1, so gamma = lambda): %TODO: is it really
% fair to say that driven-oscillator behavior in general doesn't depend on
% gamma?
% dw/dt = (lambda + i*omega)*w - lambda*|w|^2*w + kappa*S(t)
% 
% Three phase-entraining mechanisms:
% reset: closed form, no time looping: w = exp(i*omega*(t-tLastEvent))
% events: impulse-only drive. Loops over events (not samples). Between
    %   events the unforced SL relaxation is solved exactly (logistic radius,
    %   uniform rotation); a kick adds kappa*weight at the event sample.
% stepper: a continuous drive. Strang splitting -- half-kick (trapezoid
        % rule) / exact free flow / half-kick. 2nd order; the free low carries the
        % stiff part (omega, lambda) exactly so f_nat up to nyquist/4 is fine...
% Convention: state at sample n INCLUDES any impulse located at sample n.

f=par.fNat(:).'; lam=par.lambda(:).'; kap=par.kappa(:).';
P=numel(f);
ev=drive.evIdx(:); evw=drive.evW(:);
evOk=ev>=1&ev<=N; ev=ev(evOk); evW=evw(evOk);
if ~isempty(ev) 
% merge events falling on the same sample (note: this should not happen...)
    [ev,~,k]=unique(ev);
    evw=accumarray(k,evw);
end

switch model
    case 'reset'
        W=simReset(N,fs,f,ev,theta0);
    case {'env', 'peakrate'}
        if isempty(drive.cont)
            W=simEvents(N,fs,f,lam,kap, ev, evw, theta0);
        else
            W=simStep(N,fs,f,lam,kap,drive.cont(:),evevw,theta0);
        end
    otherwise
        error('slSimulate:model','unknown model "%s"',model);
end
end
% ---
function W=simReset(N,fs,f,ev,theta0)
    n=(1:N).';
    last=zeros(N,1);
    last(ev)=ev;
    last=cummax(last); % index of most recent event (0 = none yet)
    pre=(last==0);
    tau=(n-last)/fs; % time since last reset
    tau(pre)=(n(pre)-1)/fs; % before 1st event: free run from theta0 NOTE: pretty sure just shifts pre-first event indices by 1 to map to time
    W=exp(1i * 2*pi * (tau *f));
    if any(pre)
        % phase-shift by theta0
        W(pre,:)=W(pre,:)*exp(1i*theta0);
    end
end
% ---
function W=simEvents(N,fs,f,lam,kap,ev,evw,theta0)
    P=numel(f);
    W=complex(zeros(N, P));
    wc=exp(1i*theta0)*ones(1,P); % state at sample c0
    % c0: current event
    c0=1;
    K=numel(ev);
    for k=1:K+1
        if k<=K
            segEnd=ev(k)-1;
        else
            segEnd=N;
        end
        if segEnd>=c0
            % model free flow between events
            W(c0:segEnd,:)=freeFlow(wc, (0:segEnd-c0).'/fs,f,lam); % state just before the kick
        end
        if k<=K
            wpre=freeFlow(wc, (ev(k) - c0)/fs, f, lam); % state just before the kick
            wc=wpre+kap*evw(k); % add kick
            c0=ev(k); % upate latest event
        end
    end
end
% ---
function W=simStep(N, fs, f, lam, kap, Sc, ev, evw, theta0)
% Sc: continuous stimulus envelope
P=numel(f);
dt=1/fs;
rot=exp(1i*2*pi*f*dt); % exact rotation per step
e2=exp(-2*lam*dt);
hk=0.5*dt*kap;
Se=zeros(N,1); Se(ev)=evw; % impulse weights (area) per sample
W=complex(zeros(N,P));
w=exp(1i*theta0)*ones(1,P);

if Se(1) ~= 0
    w=w+kap*Se(1);
end
W(1,:)=w;
for n=1:N-1
    w= w + hk * Sc(n);
    u= real(w).^2 + imag(w).^2;
    w= w .* rot .* (u + (1-u).*e2).^(-0.5); % exact unforced flow over dt
    w= w + hk * Sc(n+1);
    if Se(n+1)~=0
        w=w+kap*Se(n+1);        
    end
    W(n+1,:)=w;
end
end
% ---
function out=freeFlow(w, tau, f, lam)
    % exact solution of the UNFORCED model, radius^2 obeys a logistic ODE:
    % u(t)= 1 / (1 + (1/u0 - 1) exp(-2 lam t)), phase advances at omega (no
    % shear).
    % tau: L x 1 times, w: 1 x P start states -> L x P
    u0=real(w).^2 + imag(w).^2;
    u0=max(u0, realmin);
    E2=exp(-2 * (tau * lam)); % L x P
    % NOTE: ^ inner parentheses needed because lam and tau vectors? or still not needed?
    s=(u0 + (1 - u0) .* E2).^(-0.5); 
    out=(w .* exp(1i*2*pi*(tau*f))) .* s;
end
