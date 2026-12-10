function t0 = slStimT0(spec, drive, stim, opts, fs)
% return first sample entering the cost for one stimulus.
% for event-driven models (reset, impulse peakRate) the oscillator
% free-runs from an arbitrary initial phase until the first event, so those
% samples carry no information.

t0=1+round(opts.burnInS * fs);
evOnly=strcmp(spec.model, 'reset') || (strcmp(spec.model,'peakrate') && isempty(drive.cont));
if evOnly
    if isempty(stim.evIdx)
        t0=stim.N+1;
        warning('evIdx empty for either reset or peakrate')
    else
        t0=max(t0, min(stim.evIdx));
    end
end