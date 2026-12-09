function scale = slDriveScale(data, dspec)
% SLDRIVESCALE Global normalization constants shared by ALL stimuli.
% (pre-stimulus normalization would silently change the relative drive
% strength of fast vs slow stimuli, and would differ between fitting and
% simulation.)
e=cell2mat({data.stim.env}.');
scale.mu=mean(e);
if dspec.demean, e0=e-scale.mu; else, e0=e; end
scale.rms=sqrt(mean(e0.^2));
scale.min=min(e); scale.max=max(e);
scale.wmean=mean(cell2mat({data.stim.ev_amp}.'));
if isempty(scale.wmean) || ~ isfinite(scale.wmean) || scale.wmean<=0
    scale.wmean=1; 
end

end