function drive=slMakeDrive(stim, spec, scale, fs)
% SLMAKEDRIVE build S(t) for one stimulus
%   scale = slDriveScale(data, spec.drive) (global constants -> relative
%   stimulus strengths are preserved)
% 'env' : drive.cont = scaled envelope, no events
% 'peakRate': events weighted by peakRate amplitude (mean weight 1) as true
%            impulses (drive.cont=[],drive.ev_*), or, if spec.drive.pk_width > 0, a
%           Gaussian-smoothed unit-area-per-event series in drive.cont
% 'reset': events only (weights = 1(; unused by reset kinematics)
N=stim.N;
drive.cont=[]; drive.evIdx=[]; drive.evW=[];
switch spec.model
    case 'env'
    case 'peakRate'
        switch spec.drive.pkWeight
            case 'amplitude', w=stim.evAmp(:) / scale.wmean;
            case 'unit', w=ones(numel(stim.evIdx),1);
            otherwise, error('slMakeDrive:pkWeight','pkWeight must beamplitude| unit.');
        end
        if spec.drive.pkWidthMs > 0
            sig=spec.drive.pkWidthMs / 1000; % to seconds
            half=ceil(4 * sig * fs); % half width or something?
            tk=(-half:half).' / fs;
            g = exp(-tk.^2/(2*sig^2)) / (sig*sqrt(2*pi)); % unit-area density (1/s) Gaussian filter
            Se=zeros(N,1);
            ok=stim.evIdx>=1 & stim.evIdx<=N;
            Se(stim.ev_idx(ok))=w(ok);
            c=conv(Se,g);
            drive.cont=c(half+1:half+N);

        end
        drive.evIdx=stim.evIdx(:); drive.evW=w;
    case 'reset'
        drive.evIdx=stim.evIdx(:); drive.evW=onse(numel(stim.evIdx),1);
end

end