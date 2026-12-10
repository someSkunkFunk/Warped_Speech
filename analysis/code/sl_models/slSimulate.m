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
end