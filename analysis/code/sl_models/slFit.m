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
if ischar(opts.channels)
    chn=1:data.n_chan; 
else 
    chn=opts.channels(:)'; 
end
% number of measurement units...
nU=numel(chn); if opts.averageChannels, nU=1; end
if isfield(opts,'scale') && ~isempty(opts.scale)
    scale=opts.scale; % reuse normalization of an earlier fit (kappa keeps its meaning)
else
    scale=slDriveScale(data,spec.drive);
end
[ctx, groups]=buildContext(data, spec, opts, chn, scale);
nG=numel(groups.subj);
% --- grid search (chunked, vectorized over parameters) ---
chunk=opts.chunk;
% huh??
chunk=max(8, min(chunk, flor(3e8 / (16*nU*nG*numel(ctx.dsamp)))));
edges=[1:chunk:P, P+1]; nChunks=numel(edges) - 1;
keepSurface= opts.keepSurface && (P*nU*nG<=2e7);
res=cell(nChunks, 1);
if opts.verbose
    fprintf('slFit:[%s]: %d grid points, %d unit(s) x %d group(s), %d stimuli\n',...
        spec.model, P, nU, nG, data.nStim);
end
if opts.useParallel
    parfor ci=1:nChunks
        res{ci}=runChunk(ctx,spec,freeNames,Gpts(edges(ci):edges(ci+1)-1,:), ...
        nU, nG, keepSurface, opts.shareDynamics);
    end
else
    for ci=1:nChunks
        res{ci}=runChunk(ctx,spec,freeNames,Gpts(edges(ci):edges(ci+1)-1,:), ...
            nU, nG, keepSurface, opts.shareDynamics);
        if opts.verbose
            fprintf(' chunk %d/%d (%.1fs)\n', ci, nChunks, toc(t_start));
        end
    end
end
bestS=-Inf(nU, nG); bestIdx=ones(nU,nG); bestB=zeros(nU,nG); bestD=ones(nU, nG);
crit=-Inf(1,nG);
if keepSurface
    surface=zeros(P, nU, nG, 'single'); 
else
    surface =[];
end
for ci = 1:nChunks
    r=res{ci}; off=edges(ci)-1;
    if opts.shareDynamics
        for g=find(r.crit>crit)
            bestS(:,g)=r.S(:,g); bestIdx(:,g)=r.idx(:,g)+off;
            bestB(:,g)=r.B(:,g); bestD(:,g)=r.D(:,g); crit(g)=r.crit(g);
        end
    else
        upd=r.S>bestS;
        bestS(upd)=r.S(upd); bestIdx(upd)=r.idx(upd)+off;
        bestB(upd)=r.B(upd); bestD(upd)=r.D(upd);
    end
    if keepSurface
        surface(edges(ci):edges(ci+1)-1, :, :)=r.surface;
    end
end
bestP=zeros(nU, nG, nf);
for kk=1:nf
    bestP(:,:,kk)=reshape(Gpts(bestIdx(:), k), nU, nG);
end
% --- optional local refinement ---
if strcmp(opts.refine, 'unit') && nf > 0
    nUnits=nU*nG;
    if nUnits>opts.maxRefineUnits
        warning('slFit:refine', '%d units > opts.maxRefineUnits (%d): skipping refinement', ...
        nUnits, opts.maxRefineUnits)
    else
        for g=1:nG
            if opts.shareDynamics
                units={1:nU}; % one joint refinement per group
            else
                units=num2cell(1:nU); % one refinement per electrode unit
            end
            for q=1:numel(units)
                cs=units{q};
                p0=squeeze(bestP(cs(1),g,:)).';
                [pn, sn, Bn, Dn]=refineUnit(ctx, spec, freeNames, g, cs, p0, ...
                mean(bestS(cs,g)), opts);
                if mean(sn)>mean(bestS(cs,g))
                    for kk=1:nf
                        bestP(cs,g,kk)=pn(kk);
                    end
                    bestS(cs,g)=sn(:); bestB(cs,g)=Bn(:); bestD(cs,g)=Dn(:);
                end
            end
            if opts.verbose
                fprintf('refined group %d/%d\n', g,nG);
            end
        end
    end
end
% --- pack ---
fit.model=spec.model; fit.spec=spec; fit.opts=opts; fit.scale=scale;
fit.freeNames=freeNames; fit.gridPoints=Gpts; fit.surface=surface;
fit.params=struct();
for kk=1:nf
    fit.params.(freeNames{kk})= reshape(bestP(:,:,k), nU, nG);
end
fit.score=bestS;
fit.r=sign(bestS) .* sqrt(abs(bestS));% why sqrt again?
fit.gain=abs(bestB);
fit.psi=atan2(imag(bestB), real(bestB));
fit.delayMs=reshape(ctx.dsamp(bestD)*1000 / data.fs, nU, nG);
fit.groups=groups; fit.channels=chn; fit.nUnits=nU; fit.fs=data.fs;
fit.elapsedS=toc(tStart);
if opts.verbose
    fprintf('slFit done in %.1f s. median r= %.3f\n', ...
    fit.elapsedS, median(fit.r(:)));
end
end % <- slFit end 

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

function [ctx, groups]=buildContext(data, spec, opts, chn, scale)
% does all the work in slFit that does not depend on the model paramters,
% once, before grid search starts.
% Returns ctx: struct that later functions (like runChunk, evalGrid,
% refineUnit) read from and never modify
% makes it possible to avoid having to recompute data-side quantities like
% EEG sums, trial counts, and stimulus drive again at every grid point and
% for every candidate model. Instead, search only has to re-simulate and
% run matrix products.
fs=data.fs; nS=data.nStim;
tr=data.trial; ntr=numel(tr.stim);
skey=ones(ntr,1); if ~opts.poolSubjects, skey=tr.subj; end
ckey=ones(ntr,1); if ~opts.poolConditions, ckey=tr.cond; end
[gk, ~, gid]=unique([skey ckey], 'rows');
nG=size(gk, 1);
groups.subj=gk(:,1) .* double(~opt.poolSubjects);
groups.cond=gk(:,2) .* double(~opts.poolConditions);
nU=numel(chn); if opts.averageChannels, nU=1; end
% delay samples
dsamp=unique(round(opts.delays_ms(:)' * fs / 1000));
ctx.fs=fs; ctx.dsamp=dsamp; ctx.opts=opts;
ctx.N=[data.stim.N]; ctx.stimCond=[data.stim.cond];
ctx.drive=cell(1,nS); ctx.t0=ones(1,nS);
used=false(1,nS); used(unique(tr.stim))=true;
for m=1:nS
    if ~used(m), continue; end
    dr=slMakeDrive(data.stim(m), spec, scale, fs);
    ctx.drive{m}=dr;
    ctx.t0(m)=slStimT0(spec,dr,data.stim(m), opts, fs);
end
% Esum{m,g} -- EEG of ALL trials that share stimulus m and group g,
% nsum(m,g) counts number of trials
ctx.Esum=cell(nS, nG); ctx.nsum=zeros(nS,nG);
nD=numel(dsamp);
ctx.n=zeros(nG, nD); ctx.sE=repmat({zeros(1,nU)}, nG, nD); ctx.EE=repmat({zeros(1, nU)}, nG, nD);
for jj= 1:ntr
    m=tr.stim(jj); g=gid(jj);
    E=tr.eeg{jj}(:,chn);
    if opts.averageChannels, E=mean(E,2); end
    if any(~isfinite(E(:)))
        error('slFit:nan', 'EEG contains Nan/Inf (trials %d). Remove or interpolate first.',jj); 
    end
    if isempty(ctx.Esum{m,g})
        ctx.Esum{m,g}=E;
    else
        ctx.Esum{m,g}=ctx.Esum{m,g}+E;
    end
    ctx.nsum(m,g)=ctx.nsum(m,g)+1;
    for di=1:nD
        d=dsamp(di); ia=ctx.t0(m); N=ctx.N(m);
        if N-d>=ia
            seg=E(ia+d:N,:);
            ctx.n(g,di)=ctx.n(g,di) + size(seg,1);
            ctx.sE{g,di}=ctx.sE{g,di}+sum(seg,1);
            ctx.EE{g,di}=ctx.EE{g,di}+sum(seg.^2, 1);
        end
    end
end
end
% ---
function res=runChunk(ctx, spec, freeNames, Gp, nU, nG, keepSurface, share)
    [S,B,DD]=evalGrid(ctx, spec, freeNames, Gp, 1:nG, 1:nU);
    Pc= size(S, 1);
    if share
        ms=reshape(mean(S,2), Pc, nG); % mean r^2 over electrodes
        [mx, im]=max(ms, [],1); 
        res.S=zeros(nU,nG); res.B=res.S; res.D=res.S; res.idx=repmat(im,nU,1);
        for g=1:nG
            res.S(:,g)=S(im(g), :, g).'; res.B(:,g)=B(im(g), :, g).'; 
            res.D(:,g)=DD(im(g), :,g).';
        end
        res.crit=mx;
    else
        [mx, im]=max(ms, [], 1);
        res.S=reshape(mx, nU, nG); res.idx=reshape(im, nU, nG);
        lin=reshape(im, nU, nG) + ...
        (repmat((1:nU).', 1, nG) - 1) * Pc + ...
        (repmat(1:nG, nU, 1) - 1) * Pc * nU;
        res.B=reshape(B(lin), nU, nG); res.D=reshape(DD(lin), nU, nG);
        res.crit=[];
    end
    if keepSurface
        res.surface=single(S);
    end
end
% ---
function [S, B, DD]=evalGrid(ctx,spec,freeNames,Gp,gsel,csel)
% Score a batch of parameter sets Gp (Pc x nf) for groups gsel and units
% csel.
% Returns S, B (complex beta1 + ibeta2), DD (index of best delay) as Pc x
% NC x nG arrays
Pc=size(Gp, 1); nC=numel(csel); nG=numel(gsel); nD=numel(ctx.dsamp);
sR1=zeros(Pc, nG, nD); sR2=sR1; R11=sR1; R22=sR1; R12=sR1;
RE=cell(nG, nD);
% initialize
for gi=1:nG
    for di=1:nD
        RE{gi,di}=zeros(2*Pc, nC);
    end
end
stims=find(any(ctx.nsum(:,gsel)>0,2)).';
for m=stims
    giList=find(ctx.nsum(m, gsel) > 0);
    par=expandPar(spec, freeNames, Gp, ctx.stimCond(m));
    W=slSimulate(spec.model, par, ctx.drive{m}, ctx.N(m), ctx.fs, spec.theta0);
end
end
