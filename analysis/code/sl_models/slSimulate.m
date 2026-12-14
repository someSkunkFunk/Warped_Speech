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
ev=drive.evIdx(:); evw=
end