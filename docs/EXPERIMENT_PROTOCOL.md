# Current video8 experiment

The study develops MM-GTGNNWR. Its eight paired numeric environmental measures remain fixed: natural space, urban form, walkability, safety, vitality, heat, air quality and traffic. Objective street-view evidence and subjective platform text retain distinct source roles. Video visual appraisals are auxiliary, rather than validated resident self-reports.

The18-column branch contains eight adverse-minus-favourable visual semantic contrasts, eight availability indicators, frame quality and coverage. Five gated source summaries supply45 values; fusion is63→32→24. Image/prompt representations share the pinned SigLIP2 revision75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2. Heat and air scores represent visible cues.

The prepared study data have8,440 native tract–years,64 overlapping geographic development directions and42,840 repeated held assessments. Source-component exclusions apply separately to outer and inner splits. Source availability, fitting eligibility and learned contribution must not be conflated. Most held units lack active direct video semantics. No dates or locations were filled to expand video support.

Three predefined MM recipes use (learning rate, correction magnitude):(.001,.025),(.002,.05),(.005,.10). Inner geographic RMSE selects the recipe and epoch. Epoch cap384; minimum stopping epoch64; patience64; evaluation every8epochs. Final seeds20261121/22/23 are all retained and averaged. The initial finite state participates in selection. Numerical divergence follows the saved finite-checkpoint policy; it does not justify dropping a seed or direction. Deep training uses CUDA only.

Four video-input arms compare AV51, video8, video8 with zero semantic scores but retained flags/support, and an AV51 no-video reference. Separately,15 methods receive the current18-column design, including seven MM component arms. The18-column final-coverage-only ablation differs from the flags-plus-support semantic control. The prespecified primary reference is local ridge; a separately registered global-ridge sensitivity reruns the full model only.

All predictions were sealed and cold-replayed before scoring this experiment. These development directions were used historically; this is not a new independent external test. Video8 did not improve mean predictive accuracy over the relevant controls. No outer-score-based model promotion is part of this release.

Private prepared inputs, provider media, coordinates, health targets and checkpoints are excluded. The release provides the executed MM operators and training loop, video feature construction, metric definitions and selected portable statistical plot functions. It does not claim to reconstruct the complete private platform acquisition pipeline or redistribute external comparator implementations or manuscript automation.
