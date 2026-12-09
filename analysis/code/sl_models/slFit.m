function fit = slFit(data, spec, opts)
% SL_FIt fit an SL model (env | peakrate | reset) to EEG by vectorized grid
% search (+ optional local refinement), with analytic gain & phase.
%   fit = sl_fit(data, spec)
%   fit = sl_fit(data, spec, opts)
% MODEL FOR EACH ELECTRODE (or ROI average)
% eeg(t) ~ A * Re( exp(i*psi) * w(t - d) )
% w is the complex SL state simulated for one parameter set; A is the
% output gain, psi the observation phase, d the neural delay.
% 
% HOW EACH QUANTITY IS ESTIMATED:
%   Searched numerically (grid, then optional fminsearch polish) 
%       f_nat, lambda, kappa: Nonlinear parameters -- those in spec with .free==true
%       d (delay) discrete candidates in opts.delays_ms (default 0 = no delay)
% 
%   Solved analytically per (closed-form least squares, no search): 
%   output gain A and observation phase psi.
%   For every parameter set, delay candidate, electrode and fit group:
%       rewrite the model as b1*Re(w) + b2*Im(w) with b1=Acos(psi),
%       b2=-Asin(psi).
%       It is linear in (b1, b2): a 2-regressor regression on Re(w) and
%       Im(w), solved from pooled sums via the 2x2 normal equations
%       (intercept removed by centering). Then A=hypot(b1, b2) and psi =
%       atan2(-b2, b1).
%   Why Delay is NOT analytic: shifting the regressors, w(t) -> w(t-d) is
%   nonlinear in d, and a delay cannot be replaced by the phase offset psi
%   (they differ after every reset or kick). So for each candidate d, the
%   regression is re-solved on the shifted regressors and the best-scoring
%   d is kept. Resolution is one sample (1000/fs ms). Because the rotation
%   of w is equivalent to changing the coupling phase (or theta_r in the
%   reset model), no separate coupling-phase parameter is searched.
% 
%   Score=explained variance r^2 of the pooled data (signed r^2 if
%   opts.phase = 'fixed')
%   OTHER OPTIONS
%       opts.delay_ms: candidate delays, e.g. 0:8:200 (default 0)
%       opts.burn_in_s: seconds at start of stimulus excluded from cost
%       opts.phase: 'free' (default; psi solved analytically) | 'fixed' (psi=opts.obs_phase)
%       opts. refine: 'none' | 'unit' (Nelder-mead polish of
%                               f_nat/lambda/kappa per unit)
%       opts.chunk: parameter sets simulated per batch
%       opts.use_parallel: parfor over chunks
%       opts.keep_surface: store the whole score grid (for sl_plot_surface)
%       opts.scale: drive-normalization struct from an earlier fit
%       (fit.scale). Needed whenever a fixed kappa from one fit is reused
%       on a different data subset.
% 
% OUTPUT fields: params (struct of nU x G arrays for the searched
% parameters), gain (A), psi, delay_ms, score, r, groups, grid_points,
% surface, scale, spec, opts
tStart= tic;
if nargin < 3 || isempty(opts), opts=struct(); end
opts=fitDefaults(opts);


if ~data.hasEeg, error('slFit:noeeg','data has no EEG.'); end

namesAll={'fNat','lambda','kappa'};
isFree=cellfun(@(n) spec.(n),namesAll);
if strcmp(spec.model,'reset') && any(isFree(2:3))
    warning('slFit:reset', 'lambda/kappa are unused by the reset model; irnoring.');
    isFree(2:3)=false;
end
freeNames=namesAll(isFree);
nf=numel(freeNames);

% --- parameter grid
% note grids dont have to be square, hence cells
gv=cell(1,nf);
for kk=1:nf
    p=spec.(freeNames{kk});
    if strcmp(p.scale,'log'), gv{kk}=logspace(log10(p.range(1)),log10(p.range(2)), p.n);
    else, gv{kk}=linspace(p.range(1), p.range(2), p.n); end
end
if nf==0
    Gpts=zeros(1,0);
else
    grids=cell(1,nf);
    [grids{:}]=ndgrid(gv{:});
    Gpts=cell2mat(cellfun(@(x) x(:), grids, 'UniformOutput',false));
end
P=size(Gpts,1);

%--- channels, groups, context ---
if ischar(opts.channels), chn=1:data.n_chan; else chn=opts.channels(:)'; end
nU=numel(chn); if opts.averageChannels, nU=1; end
if isfield(opts,'scale') && ~isempty(opts.scale)
    scale=opts.scale; % reuse normalization of an earlier fit (kappa keeps its meaning)
else
    scale=slDriveScale(data,spec.drive);
end


%% --- local functions
function o=fitDefaults(o)
d=struct('poolSubjects', true, 'poolConditions', true, 'channels','each', ...
    'averageChannels', false, 'shareDynamics', false, 'delaysMs',0,'burnInS',0, ...
    'phase','free','obsPhase',0,'refine','none','maxRefineUnits',60, 'refineMaxeval',120, ...
    'chunk', 265, 'useParallel',false,'scale',[],'keepSurface',true,'verbose',true);
f=fieldnames(d);
for kk=1:numel(f)
    if ~isfield(o,f{kk}), o.(f{kk})=d.(f{kk}); end
end

end
