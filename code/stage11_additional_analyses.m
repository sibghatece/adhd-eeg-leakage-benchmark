%% stage11_additional_analyses.m
%  STAGE 11 - Additional analyses: referral sensitivity, known-effect check, age control, re-centring,
%  permutation and confidence-interval analyses.
%
%  PART A  TDBRAIN controls: cross-tabulation of formal_status against referral indication (and study
%          membership), then a sensitivity analysis restricted to adults REFERRED AS HEALTHY. Table 3 is
%          regenerated with the 10-epoch criterion applied (176 controls, the same matched cohort as Table 2),
%          participant-level bootstrap 95% CIs and 1000-shuffle permutation tests.
%  PART B  Known-effect check in the dry-electrode cohort D4: older versus younger half of each diagnostic
%          group (so diagnosis is balanced across the two classes), same leakage-free pipeline (P3, RF),
%          plus participant-level Spearman correlations of band power with age.
%  PART C  Matched D4 (43/43): all nine families under P3 (RF), with and without fold-internal regression of age.
%          The run without regression must reproduce the D4m row of Table 2 (same seeds, same code path).
%  PART D  Cross-cohort transfer with label-free Riemannian re-centring (Zanini et al. 2018): each cohort's
%          covariances are whitened by that cohort's own Riemannian mean before the tangent-space map.
%          D1 <-> matched D4 (19 channels, CAR) and matched D2 <-> D3 (Cz, F4).
%  PART E  Table 4(a) regenerated: 16 covariance variants on D1 and on matched D4, five repetitions for every
%          row, participant-level bootstrap CIs; on D1, 1000 label permutations with a max-statistic
%          correction across the 16 variants (checkpointed, resumes if interrupted).
%  PART F  Matched D2, 1-30 Hz log power (26 ch): 1000-shuffle permutation test (and with age regressed
%          within folds), plus bootstrap CI.
%  PART G  Participant-level 95% CIs for every cell of Table 2 (normal approximation from the sensitivity,
%          specificity and group sizes in T_stage9_master.csv) and for EEGNet if its CSV is present.
%
%  Test statistic for every permutation test: participant-level balanced accuracy of ONE subject-grouped
%  5-fold partition, computed with exactly the same function and settings for the observed labels and for
%  every shuffle (the observed value is therefore not the mean over repetitions reported in the tables).
%  p = (1 + #{null >= observed}) / (N + 1).
%
%  Outputs in <ROOT>\Stage11_Additional : Stage11_Report.txt and one CSV per part.
%  No readtable / readcell. Parallel Computing Toolbox used if present (optional).

clear; clc; close all;
ROOT  = 'C:\Users\Admin\Documents\WROK_WORK_WORK\Next_phase_Mental_Disorders\3_Problem_3_ADHD_ThreeDatasets+Paper';
IN    = fullfile(ROOT, 'Stage1b_Epochs');
OUT   = fullfile(ROOT, 'Stage11_Additional');
D2_XLSX = fullfile(ROOT, 'Dataset2_TDBRAIN_Dataset_V3_1_Encr', 'TDBRAIN_participants_V3.xlsx');
CSV5  = fullfile(ROOT, 'Stage5_Metadata', 'T_stage5_subjects.csv');
CSV9  = fullfile(ROOT, 'Stage9_Master', 'T_stage9_master.csv');
CSV9B = fullfile(ROOT, 'Stage9b_EEGNet', 'T_stage9b_eegnet.csv');

RUN = struct('A', true, 'F', true, 'D', true, 'B', true, 'C', true, 'G', true, 'E', true);   % E is the long one (permutations)
SEED0 = 2026; K = 5; MIN_EP = 10;
N_PERM = 1000;            % shuffles for every permutation test
PERM_TREES = 50;          % trees in the permutation statistic (epoch-level cohorts)
N_BOOT = 2000;            % bootstrap resamples for participant-level CIs
R_SPEC = 20; SPEC_TREES = 200;                % Table 3 protocol (as Stage 6)
R_P3 = 3; K_INNER = 3; K_GRID = [10 30 100]; NO_SEL_BELOW = 60; RF_TREES = 100; INNER_MAX_ROWS = 3000;
GRID.RF_MinLeaf = [1 5];
R_T4 = 5;                 % repetitions for every Table 4(a) row
E_CHUNK = 40;             % permutations per checkpoint in Part E
E_D4_PERMS = false;       % set true to also run 1000 shuffles for the 16 matched-D4 variants (doubles Part E time)
MONT.frontal7 = {'Fp1','F7','F3','Fz','F4','F8','Fp2'};
MONT.central9 = {'Fz','Cz','Pz','C3','C4','F3','F4','P3','P4'};
MONT.all19    = {'Fz','Cz','Pz','C3','T3','C4','T4','Fp1','Fp2','F3','F4','F7','F8','P3','P4','T5','T6','O1','O2'};
BMAP = containers.Map({'T3','T4','T5','T6'}, {'T7','T8','P7','P8'});      % IEEE name -> BALLADEER name
FAMILIES = {'BandPower','LogVar','timedomain','entropy','nonlinear','wavelet','vmd','PSR','riemannian'};

if ~isfolder(OUT), mkdir(OUT); end
fid = fopen(fullfile(OUT, 'Stage11_Report.txt'), 'a', 'n', 'UTF-8'); assert(fid > 0); cl = onCleanup(@() fclose(fid));
L = @(varargin) logline(fid, varargin{:});
L('\n\n################ STAGE 11 - ADDITIONAL ANALYSES   %s', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
L('permutations %d (PERM_TREES %d) | bootstrap %d | seed %d', N_PERM, PERM_TREES, N_BOOT, SEED0);
if license('test', 'Distrib_Computing_Toolbox') && ~isempty(ver('parallel')), try, if isempty(gcp('nocreate')), parpool; end, catch, end, end

%% =====================================================================================================
%% PART A - TDBRAIN referral cross-tab and sensitivity analysis
%% =====================================================================================================
if RUN.A
    L('\n======================================== PART A. TDBRAIN controls: formal status x referral indication');
    % ---- participants sheet
    [~, ~, raw] = xlsread(D2_XLSX, 1);
    hdr = cellfun(@toStr, raw(1, :), 'UniformOutput', false); rows = raw(2:end, :);
    col = @(cands) findCol(hdr, cands);
    cId = col({'TDBRAIN_ID', 'participants_ID', 'participant_id'}); cSt = col({'formal_status'}); cInd = col({'indication'});
    cDs = col({'Dataset'}); cSes = col({'sessID', 'session'}); cAge = col({'age'}); cSex = col({'gender', 'sex'}); cDR = col({'DISC/REP', 'DISC_REP'});
    P.id = cellfun(@toStr, rows(:, cId), 'UniformOutput', false);
    P.status = cellfun(@(x) upper(toStr(x)), rows(:, cSt), 'UniformOutput', false);
    P.ind = cellfun(@(x) upper(toStr(x)), rows(:, cInd), 'UniformOutput', false);
    P.ds = cellfun(@toStr, rows(:, cDs), 'UniformOutput', false);
    P.ses = cellfun(@toNum, rows(:, cSes)); P.age = cellfun(@toNum, rows(:, cAge)); P.sex = cellfun(@toNum, rows(:, cSex));
    if ~isempty(cDR), P.dr = cellfun(@(x) upper(toStr(x)), rows(:, cDR), 'UniformOutput', false); else, P.dr = repmat({''}, numel(P.id), 1); end
    s1 = P.ses == 1;
    L('participants sheet: %d rows, %d session-1 rows, %d unique IDs', numel(P.id), nnz(s1), numel(unique(P.id)));
    L('\nA1. Session-1 rows, all ages: formal_status (rows) x indication string (count)');
    crossTab(L, P.status(s1), P.ind(s1), {'HEALTHY', 'ADHD', 'MDD', 'OCD', 'INSOMNIA'});
    ad = s1 & P.age >= 18;
    L('\nA2. Session-1 rows, adults (>= 18 y): formal_status x indication string');
    crossTab(L, P.status(ad), P.ind(ad), {'HEALTHY', 'ADHD', 'MDD', 'OCD', 'INSOMNIA'});
    L('\nA3. Indication counts over ALL session-1 rows (compare with Table 1 of the data paper, Healthy = 47 sessions)');
    tok = cellfun(@indTokens, P.ind(s1), 'UniformOutput', false); allTok = [tok{:}];
    [u, ~, k] = unique(allTok); cnt = accumarray(k(:), 1); [~, o] = sort(cnt, 'descend');
    for i = o(:)', L('    %-14s %4d', u{i}, cnt(i)); end
    L('    rows whose indication contains HEALTHY: %d (all ages), %d (adults)', nnz(cellfun(@(t) any(strcmp(t, 'HEALTHY')), tok)), ...
        nnz(cellfun(@(t) any(strcmp(t, 'HEALTHY')), cellfun(@indTokens, P.ind(ad), 'UniformOutput', false))));

    % ---- analysed subjects (Stage 5 table), 10-epoch criterion
    T5 = readStage5(CSV5);
    ok = T5.nEp >= MIN_EP;
    L('\nStage 5 table: %d rows; %d meet the %d-epoch criterion. By group (all / kept): %s', numel(T5.id), nnz(ok), MIN_EP, ...
        strjoin(cellfun(@(g) sprintf('%s %d/%d', g, nnz(strcmp(T5.group, g)), nnz(strcmp(T5.group, g) & ok)), unique(T5.group)', 'UniformOutput', false), ', '));
    T5 = subsetT5(T5, ok);
    % join referral indication and study from the sheet (session 1)
    T5.indX = cell(numel(T5.id), 1); T5.dsX = T5.indX;
    for i = 1:numel(T5.id)
        r = find(strcmp(P.id, T5.id{i}) & P.ses == 1, 1); if isempty(r), T5.indX{i} = ''; T5.dsX{i} = ''; else, T5.indX{i} = P.ind{r}; T5.dsX{i} = P.ds{r}; end
    end
    isHC = strcmp(T5.group, 'HC'); isA = strcmp(T5.group, 'ADHD'); isMDD = strcmp(T5.group, 'MDD'); isOCD = strcmp(T5.group, 'OCD'); isINS = strcmp(T5.group, 'INSOMNIA');
    isOth = isMDD | isOCD | isINS;
    hcTok = cellfun(@indTokens, T5.indX, 'UniformOutput', false);
    isRef = isHC & cellfun(@(t) ~isempty(t) && all(strcmp(t, 'HEALTHY')), hcTok);
    L('\nA4. The %d analysed healthy controls (formal_status HEALTHY, adult, session 1, >= %d epochs) by referral indication:', nnz(isHC), MIN_EP);
    [u, ~, k] = unique(T5.indX(isHC)); cnt = accumarray(k(:), 1); [~, o] = sort(cnt, 'descend');
    for i = o(:)', L('    indication "%s": %d', u{i}, cnt(i)); end
    L('    -> referred as healthy (indication HEALTHY only): %d ; other or missing indication: %d', nnz(isRef), nnz(isHC & ~isRef));
    L('A5. Study membership (Dataset column) of the analysed controls, referred-healthy vs other:');
    for grpMask = {isRef, isHC & ~isRef}
        [u, ~, k] = unique(T5.dsX(grpMask{1})); cnt = accumarray(k(:), 1);
        L('    %s', strjoin(arrayfun(@(i) sprintf('%s=%d', u{i}, cnt(i)), 1:numel(u), 'UniformOutput', false), ', '));
    end
    L('    ADHD patients by referral indication: %s', tabStr(T5.indX(isA)));

    % ---- global log power comparisons
    L('\nA6. Global log power 1-30 Hz: Welch t, Cohen d, AUC');
    gl = T5.glob; refs = {'HC all', isHC; 'HC referred healthy', isRef; 'HC other indication', isHC & ~isRef};
    for rr = 1:size(refs, 1)
        for gg = {'ADHD', isA; 'MDD', isMDD; 'OCD', isOCD; 'INSOMNIA', isINS}'
            cmpGroups(L, gl, gg{2}, refs{rr, 2}, sprintf('%-8s vs %s', gg{1}, refs{rr, 1}));
        end
    end
    cmpGroups(L, gl, isRef, isHC & ~isRef, 'HC referred healthy vs HC other indication');
    L('    ages: HC referred healthy %.1f +/- %.1f (n=%d, male %.0f%%); HC other %.1f +/- %.1f (n=%d); ADHD %.1f +/- %.1f (n=%d)', ...
        mean(T5.age(isRef)), std(T5.age(isRef)), nnz(isRef), 100 * mean(T5.sex(isRef) == 1), mean(T5.age(isHC & ~isRef)), std(T5.age(isHC & ~isRef)), nnz(isHC & ~isRef), ...
        mean(T5.age(isA)), std(T5.age(isA)), nnz(isA));

    % ---- matched ADHD-vs-HC cohort identical to Table 2 (Stage 9): matching on the store order
    T = load(fullfile(IN, 'D2_TDBRAIN_epochs.mat')); S2 = dropSparseS(T.S, MIN_EP); clear T
    [subj2, ia2] = unique(S2.subject);
    keep2 = matchSubjects(subj2, double(S2.label(ia2)), double(S2.age(ia2)), double(S2.sex(ia2)), 2, SEED0);
    keepIDs = cellstr(string(S2.subjectID(ia2(ismember(subj2, keep2)))));
    inM = ismember(T5.id, keepIDs);
    L('\nTable 2 matched cohort recovered from the store: %d ADHD + %d HC (expected 56 + 112)', nnz(inM & isA), nnz(inM & isHC));
    clear S2

    X = T5.lp;                                          % 26 channel log powers 1-30 Hz
    covAS = [T5.age, T5.sex];
    fA = fopen(fullfile(OUT, 'T_stage11_A_table3.csv'), 'w');
    fprintf(fA, 'experiment,controls,n_pos,n_neg,age_pos,age_neg,BAL,BAL_sd,BAL_CI_lo,BAL_CI_hi,SEN,SPE,AUC,AUC_sd,MCC,perm_obs,perm_p,null_mean,null_max,MDD_labelledADHD,OCD_labelledADHD,INS_labelledADHD\n');
    % experiment list: {name, controls label, pos idx, neg idx, score others?, covariates}
    oth = find(isOth);
    % referred-healthy matched set: ratio 2 if possible, otherwise 1
    refIdx = find(isRef); aIdx = find(isA);
    ratioRef = ifelse(numel(refIdx) >= 2 * numel(aIdx), 2, 1);
    [pR, nR] = matchIdx(aIdx, refIdx, T5.age, T5.sex, ratioRef, SEED0);
    [pM, nM] = matchIdx(aIdx, find(isMDD), T5.age, T5.sex, 2, SEED0);
    EXP = {
        'ADHD_vs_HC_matched',            'all controls',      find(inM & isA),  find(inM & isHC), true,  [];
        'ADHD_vs_MDD_matched',           'none',              pM,               nM,               false, [];
        'ADHD_vs_allOtherPatients',      'none',              aIdx,             oth,              false, [];
        'anyPatient_vs_HC',              'all controls',      find(~isHC),      find(isHC),       false, [];
        'MDD_vs_HC',                     'all controls',      find(isMDD),      find(isHC),       false, [];
        'ADHD_vs_HCref_matched',         'referred healthy',  pR,               nR,               true,  [];
        'ADHD_vs_HCref_unmatched_ageSexReg', 'referred healthy', aIdx,          refIdx,           true,  covAS;
        'anyPatient_vs_HCref',           'referred healthy',  find(~isHC),      refIdx,           false, [];
        'MDD_vs_HCref',                  'referred healthy',  find(isMDD),      refIdx,           false, [];
        'ADHD_vs_HCother',               'other-indication controls', aIdx,     find(isHC & ~isRef), false, []};
    for e = 1:size(EXP, 1)
        pos = EXP{e, 3}(:); neg = EXP{e, 4}(:);
        if numel(neg) < 10 || numel(pos) < 10, L('\n  %s: too few participants (%d/%d), skipped', EXP{e, 1}, numel(pos), numel(neg)); continue; end
        idx = [pos; neg]; y = [ones(numel(pos), 1); zeros(numel(neg), 1)]; g = (1:numel(idx))'; Xe = X(idx, :);
        cv = []; if ~isempty(EXP{e, 6}), cv = EXP{e, 6}(idx, :); end
        others = []; othCv = []; if EXP{e, 5}, others = X(oth, :); if ~isempty(cv), othCv = EXP{e, 6}(oth, :); end, end
        [ms, PS, othScore] = cvRun(Xe, y, g, K, R_SPEC, SPEC_TREES, 1, SEED0, others, cv, othCv);
        ci = bootBA(PS, N_BOOT, SEED0);
        msObs = cvRun(Xe, y, g, K, 1, SPEC_TREES, 1, SEED0, [], cv, []); obs = msObs.BAL;
        [p, nullB] = permTest(Xe, y, g, K, SPEC_TREES, 1, SEED0, N_PERM, obs, cv, []);
        lab = {NaN, NaN, NaN};
        if EXP{e, 5}
            gOth = T5.group(oth); oLab = double(othScore > 0.5);
            lab = {100 * mean(oLab(strcmp(gOth, 'MDD'))), 100 * mean(oLab(strcmp(gOth, 'OCD'))), 100 * mean(oLab(strcmp(gOth, 'INSOMNIA')))};
        end
        L('\n  %-34s [%s] n=%d/%d (age %.1f/%.1f)', EXP{e, 1}, EXP{e, 2}, numel(pos), numel(neg), mean(T5.age(pos)), mean(T5.age(neg)));
        L('     BAL %.1f +/- %.1f  [95%% CI %.1f, %.1f]  SEN %.1f  SPE %.1f  AUC %.3f +/- %.3f  MCC %.3f', mean([ms.BAL]), std([ms.BAL]), ci(1), ci(2), ...
            mean([ms.SEN]), mean([ms.SPE]), mean([ms.AUC]), std([ms.AUC]), mean([ms.MCC]));
        L('     permutation: statistic %.1f, null mean %.1f, null max %.1f, p = %.4f (%d shuffles)', obs, mean(nullB), max(nullB), p, N_PERM);
        if EXP{e, 5}, L('     other patients labelled ADHD: MDD %.1f%%, OCD %.1f%%, insomnia %.1f%%', lab{:}); end
        fprintf(fA, '%s,%s,%d,%d,%.1f,%.1f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f,%.2f,%.4f,%.2f,%.2f,%.1f,%.1f,%.1f\n', EXP{e, 1}, EXP{e, 2}, numel(pos), numel(neg), ...
            mean(T5.age(pos)), mean(T5.age(neg)), mean([ms.BAL]), std([ms.BAL]), ci(1), ci(2), mean([ms.SEN]), mean([ms.SPE]), mean([ms.AUC]), std([ms.AUC]), mean([ms.MCC]), ...
            obs, p, mean(nullB), max(nullB), lab{:});
    end
    fclose(fA);
end

%% =====================================================================================================
%% PART F - matched D2, 1-30 Hz log power: 1000 permutations, CI
%% =====================================================================================================
if RUN.F
    L('\n======================================== PART F. Matched D2, 1-30 Hz log power (26 ch)');
    T = load(fullfile(IN, 'D2_TDBRAIN_epochs.mat')); S2 = dropSparseS(T.S, MIN_EP); clear T
    [subj2, ia2] = unique(S2.subject);
    keep2 = matchSubjects(subj2, double(S2.label(ia2)), double(S2.age(ia2)), double(S2.sex(ia2)), 2, SEED0);
    S2 = subsetS(S2, ismember(S2.subject, keep2));
    X = logPower130(S2); y = double(S2.label(:)); g = double(S2.subject(:)); ag = double(S2.age(:)); clear S2
    L('cohort: %d participants (ADHD %d), %d epochs', numel(unique(g)), numel(unique(g(y == 1))), numel(y));
    fF = fopen(fullfile(OUT, 'T_stage11_F_d2_logpower.csv'), 'w');
    fprintf(fF, 'analysis,BAL,BAL_sd,BAL_CI_lo,BAL_CI_hi,AUC,perm_obs,perm_p,null_mean,null_95,null_max\n');
    for v = 1:2
        cv = []; nm = 'logpower_1_30'; if v == 2, cv = ag; nm = 'logpower_1_30_ageRegressedInFold'; end
        [ms, PS] = cvRun(X, y, g, K, 5, RF_TREES, 5, SEED0, [], cv, []); ci = bootBA(PS, N_BOOT, SEED0);
        msObs = cvRun(X, y, g, K, 1, PERM_TREES, 5, SEED0, [], cv, []); obs = msObs.BAL;
        [p, nullB] = permTest(X, y, g, K, PERM_TREES, 5, SEED0, N_PERM, obs, cv, []);
        L('  %-34s BAL %.1f +/- %.1f [%.1f, %.1f] AUC %.3f | perm stat %.1f, null mean %.1f, 95th %.1f, max %.1f, p = %.4f', nm, mean([ms.BAL]), std([ms.BAL]), ci(1), ci(2), ...
            mean([ms.AUC]), obs, mean(nullB), prctile(nullB, 95), max(nullB), p);
        fprintf(fF, '%s,%.2f,%.2f,%.2f,%.2f,%.3f,%.2f,%.4f,%.2f,%.2f,%.2f\n', nm, mean([ms.BAL]), std([ms.BAL]), ci(1), ci(2), mean([ms.AUC]), obs, p, mean(nullB), prctile(nullB, 95), max(nullB));
    end
    fclose(fF);
end

%% =====================================================================================================
%% PART D - transfer with label-free Riemannian re-centring
%% =====================================================================================================
if RUN.D
    L('\n======================================== PART D. Cross-cohort transfer with Riemannian re-centring (per cohort, label-free)');
    fD = fopen(fullfile(OUT, 'T_stage11_D_recentring.csv'), 'w');
    fprintf(fD, 'source,target,channels,variant,alignment,epoch_BAL,epoch_AUC,subject_BAL,subject_AUC,subject_MCC\n');
    % children: D1 and matched D4, 19 common channels, CAR over the 19
    T = load(fullfile(IN, 'D1_IEEE_epochs.mat')); S1 = dropSparseS(T.S, MIN_EP);
    T = load(fullfile(IN, 'D4_BALLADEER_epochs.mat')); S4 = dropSparseS(T.S, MIN_EP); clear T
    [subj, ia] = unique(S4.subject); S4 = subsetS(S4, ismember(S4.subject, matchSubjects(subj, double(S4.label(ia)), double(S4.age(ia)), double(S4.sex(ia)), 1, SEED0)));
    ch4 = cellfun(@(x) mapName(BMAP, x), MONT.all19, 'UniformOutput', false);
    A = cohortCov(S1, MONT.all19, true); B = cohortCov(S4, ch4, true);
    L('D1: %d epochs used of %d | matched D4: %d epochs used of %d (epochs with a missing channel among the 19 are excluded here)', nnz(A.ok), numel(A.ok), nnz(B.ok), numel(B.ok));
    transferBlock(L, fD, A, B, 'D1_IEEE', 'D4m_BALLADEER', '19 CAR', {'full', 'corr'}, RF_TREES, SEED0);
    transferBlock(L, fD, B, A, 'D4m_BALLADEER', 'D1_IEEE', '19 CAR', {'full', 'corr'}, RF_TREES, SEED0);
    clear S1 S4 A B
    % adults: matched D2 and D3, Cz and F4, native reference
    T = load(fullfile(IN, 'D2_TDBRAIN_epochs.mat')); S2 = dropSparseS(T.S, MIN_EP);
    [subj, ia] = unique(S2.subject); S2 = subsetS(S2, ismember(S2.subject, matchSubjects(subj, double(S2.label(ia)), double(S2.age(ia)), double(S2.sex(ia)), 2, SEED0)));
    T = load(fullfile(IN, 'D3_MENDELEY_epochs.mat')); S3 = dropSparseS(T.S, MIN_EP); clear T
    A = cohortCov(S2, {'Cz', 'F4'}, false); B = cohortCov(S3, {'Cz', 'F4'}, false);
    transferBlock(L, fD, A, B, 'D2m_TDBRAIN', 'D3_MENDELEY', 'Cz F4', {'full'}, RF_TREES, SEED0);
    transferBlock(L, fD, B, A, 'D3_MENDELEY', 'D2m_TDBRAIN', 'Cz F4', {'full'}, RF_TREES, SEED0);
    clear S2 S3 A B
    fclose(fD);
end

%% =====================================================================================================
%% PART B - known-effect check on D4 (older vs younger half within each diagnostic group)
%% =====================================================================================================
if RUN.B
    L('\n======================================== PART B. D4 known-effect check: older vs younger half (diagnosis balanced)');
    FB = loadStore(ROOT, 'BandPower', 'D4_BALLADEER'); FB = dropSparse(FB, MIN_EP);
    [subj, ia] = unique(FB.subject); lab = FB.label(ia); ageS = FB.age(ia);
    rng(SEED0); older = false(size(subj));
    for c = [0 1]
        m = find(lab == c); [~, o] = sortrows([ageS(m), rand(numel(m), 1)]); older(m(o(floor(numel(m) / 2) + 1:end))) = true;
    end
    yS = double(older); [~, loc] = ismember(FB.subject, subj);
    L('all D4 participants with labels: %d (ADHD %d, HC %d) | older half %d (mean age %.1f, range %g-%g), younger half %d (mean age %.1f, range %g-%g)', ...
        numel(subj), nnz(lab == 1), nnz(lab == 0), nnz(older), mean(ageS(older)), min(ageS(older)), max(ageS(older)), nnz(~older), mean(ageS(~older)), min(ageS(~older)), max(ageS(~older)));
    L('ADHD share: older half %.0f%%, younger half %.0f%%', 100 * mean(lab(older)), 100 * mean(lab(~older)));
    fB = fopen(fullfile(OUT, 'T_stage11_B_d4_age.csv'), 'w'); fprintf(fB, 'family,nFeatures,BAL,BAL_sd,BAL_CI_lo,BAL_CI_hi,SEN,SPE,AUC,AUC_sd,perm_obs,perm_p,null_mean,null_max\n');
    for fam = {'BandPower', 'LogVar', 'riemannian'}
        F = dropSparse(loadStore(ROOT, fam{1}, 'D4_BALLADEER'), MIN_EP); assert(isequal(F.subject, FB.subject), 'store rows differ');
        Xf = F.feat; Xf = Xf(:, ~all(isnan(Xf), 1)); y = yS(loc); g = F.subject;
        [ms, PS] = runP3(Xf, y, g, [], R_P3, K, K_INNER, K_GRID, NO_SEL_BELOW, RF_TREES, INNER_MAX_ROWS, GRID, SEED0);
        ci = bootBA(PS, N_BOOT, SEED0);
        msObs = cvRun(Xf, y, g, K, 1, PERM_TREES, 5, SEED0, [], [], []); obs = msObs.BAL;
        [p, nullB] = permTest(Xf, y, g, K, PERM_TREES, 5, SEED0, N_PERM, obs, [], []);
        L('  %-11s (%4d feat) P3 RF BAL %.1f +/- %.1f [%.1f, %.1f] SEN %.1f SPE %.1f AUC %.3f | perm stat %.1f null mean %.1f max %.1f p = %.4f', fam{1}, size(Xf, 2), ...
            mean([ms.BAL]), std([ms.BAL]), ci(1), ci(2), mean([ms.SEN]), mean([ms.SPE]), mean([ms.AUC]), obs, mean(nullB), max(nullB), p);
        fprintf(fB, '%s,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%.2f,%.4f,%.2f,%.2f\n', fam{1}, size(Xf, 2), mean([ms.BAL]), std([ms.BAL]), ci(1), ci(2), ...
            mean([ms.SEN]), mean([ms.SPE]), mean([ms.AUC]), std([ms.AUC]), obs, p, mean(nullB), max(nullB));
    end
    fclose(fB);
    % descriptive: participant-level Spearman correlation of age with relative band power and log variance
    T = load(fullfile(ROOT, 'Stage2b_Features', 'D4_BALLADEER_features.mat')); G = T.F; clear T
    keepE = ismember(double(G.subject(:)), subj); [~, k] = ismember(double(G.subject(keepE)), subj);
    nm = lower(string(G.bpNames));
    L('  Spearman correlation with age (participant means over epochs and channels): all / HC only / ADHD only');
    for b = {'delta', 'theta', 'alpha', 'beta', 'thetabeta'}
        cols = endsWith(nm, "_bp_" + b{1}); v = mean(double(G.bp(keepE, cols)), 2, 'omitnan'); vs = accumarray(k, v, [], @mean);
        L('    relative %-9s rho %+.2f (p %.1e) / %+.2f / %+.2f', b{1}, spear(vs, ageS), spearP(vs, ageS), spear(vs(lab == 0), ageS(lab == 0)), spear(vs(lab == 1), ageS(lab == 1)));
    end
    v = mean(double(G.logvar(keepE, :)), 2, 'omitnan'); vs = accumarray(k, v, [], @mean);
    L('    global log variance rho %+.2f (p %.1e) / %+.2f / %+.2f', spear(vs, ageS), spearP(vs, ageS), spear(vs(lab == 0), ageS(lab == 0)), spear(vs(lab == 1), ageS(lab == 1)));
    clear G
end

%% =====================================================================================================
%% PART C - matched D4, nine families, with and without fold-internal age regression
%% =====================================================================================================
if RUN.C
    L('\n======================================== PART C. Matched D4: P3 RF, without / with age regressed within training folds');
    FB = dropSparse(loadStore(ROOT, 'BandPower', 'D4_BALLADEER'), MIN_EP); [subj, ia] = unique(FB.subject);
    keep4 = matchSubjects(subj, FB.label(ia), FB.age(ia), FB.sex(ia), 1, SEED0);
    m = ismember(FB.subject, keep4); [~, ia2] = unique(FB.subject(m)); ag = FB.age(m); lb = FB.label(m);
    L('matched D4: %d participants, mean age ADHD %.1f / HC %.1f', numel(keep4), mean(ag(ia2(lb(ia2) == 1))), mean(ag(ia2(lb(ia2) == 0))));
    fC = fopen(fullfile(OUT, 'T_stage11_C_d4_ageReg.csv'), 'w');
    fprintf(fC, 'family,nFeatures,BAL_noReg,BAL_noReg_sd,CI_noReg_lo,CI_noReg_hi,AUC_noReg,BAL_ageReg,BAL_ageReg_sd,CI_ageReg_lo,CI_ageReg_hi,AUC_ageReg\n');
    for fam = FAMILIES
        F = loadStore(ROOT, fam{1}, 'D4_BALLADEER'); if isempty(F), L('  %s: no store', fam{1}); continue; end
        F = dropSparse(F, MIN_EP); m = ismember(F.subject, keep4);
        Xf = F.feat(m, :); Xf = Xf(:, ~all(isnan(Xf), 1)); y = F.label(m); g = F.subject(m); a = F.age(m);
        [m0, P0] = runP3(Xf, y, g, [], R_P3, K, K_INNER, K_GRID, NO_SEL_BELOW, RF_TREES, INNER_MAX_ROWS, GRID, SEED0); c0 = bootBA(P0, N_BOOT, SEED0);
        [m1, P1] = runP3(Xf, y, g, a, R_P3, K, K_INNER, K_GRID, NO_SEL_BELOW, RF_TREES, INNER_MAX_ROWS, GRID, SEED0); c1 = bootBA(P1, N_BOOT, SEED0);
        L('  %-11s (%4d feat) no regression BAL %.1f +/- %.1f [%.1f, %.1f] AUC %.3f | age regressed BAL %.1f +/- %.1f [%.1f, %.1f] AUC %.3f', fam{1}, size(Xf, 2), ...
            mean([m0.BAL]), std([m0.BAL]), c0(1), c0(2), mean([m0.AUC]), mean([m1.BAL]), std([m1.BAL]), c1(1), c1(2), mean([m1.AUC]));
        fprintf(fC, '%s,%d,%.2f,%.2f,%.2f,%.2f,%.3f,%.2f,%.2f,%.2f,%.2f,%.3f\n', fam{1}, size(Xf, 2), mean([m0.BAL]), std([m0.BAL]), c0(1), c0(2), mean([m0.AUC]), ...
            mean([m1.BAL]), std([m1.BAL]), c1(1), c1(2), mean([m1.AUC]));
    end
    fclose(fC);
    L('  (the "no regression" column must equal the D4m row of Table 2; any difference means the run is not reproducing Stage 9)');
end

%% =====================================================================================================
%% PART G - participant-level CIs for Table 2 (normal approximation)
%% =====================================================================================================
if RUN.G
    L('\n======================================== PART G. Table 2 participant-level 95%% CIs (normal approximation, RF, P3)');
    NGRP = containers.Map({'D1_IEEE', 'D2m_TDBRAIN', 'D3_MENDELEY', 'D4m_BALLADEER', 'D5_OSF'}, {[61 60], [56 112], [37 42], [43 43], [100 44]});
    fG = fopen(fullfile(OUT, 'T_stage11_G_table2_CI.csv'), 'w'); fprintf(fG, 'cohort,family,BAL,SEN,SPE,CI_lo,CI_hi,half_width\n');
    R9 = readCsvSimple(CSV9);
    if ~isempty(R9)
        for c = keys(NGRP)
            n = NGRP(c{1}); line = sprintf('  %-14s', c{1});
            for fam = FAMILIES
                r = find(strcmp(R9.cohort, c{1}) & strcmp(R9.family, fam{1}) & strcmp(R9.protocol, 'P3_subjectCV') & strcmp(R9.classifier, 'RF') & strcmp(R9.level, 'subject'), 1);
                if isempty(r), continue; end
                [lo, hi] = baCI(R9.SEN(r), R9.SPE(r), n(1), n(2));
                line = [line, sprintf(' %s %.1f [%.1f, %.1f];', fam{1}, R9.BAL(r), lo, hi)]; %#ok<AGROW>
                fprintf(fG, '%s,%s,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n', c{1}, fam{1}, R9.BAL(r), R9.SEN(r), R9.SPE(r), lo, hi, (hi - lo) / 2);
            end
            L('%s', line);
        end
    else
        L('  !! %s not found', CSV9);
    end
    R9b = readCsvSimple(CSV9B);
    if ~isempty(R9b) && isfield(R9b, 'cohort')
        for c = keys(NGRP)
            r = find(strcmp(R9b.cohort, c{1}) & contains(R9b.protocol, 'P3') & strcmp(R9b.level, 'subject'), 1); if isempty(r), continue; end
            n = NGRP(c{1}); [lo, hi] = baCI(R9b.SEN(r), R9b.SPE(r), n(1), n(2));
            L('  EEGNet %-14s BAL %.1f [%.1f, %.1f]', c{1}, R9b.BAL(r), lo, hi);
            fprintf(fG, '%s,EEGNet,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n', c{1}, R9b.BAL(r), R9b.SEN(r), R9b.SPE(r), lo, hi, (hi - lo) / 2);
        end
    end
    fclose(fG);
end

%% =====================================================================================================
%% PART E - Table 4(a) regenerated, CIs, max-statistic permutation on D1 (long; checkpointed)
%% =====================================================================================================
if RUN.E
    L('\n======================================== PART E. Covariance variants (Table 4(a)), %d repetitions per row', R_T4);
    T = load(fullfile(IN, 'D1_IEEE_epochs.mat')); S1 = dropSparseS(T.S, MIN_EP);
    T = load(fullfile(IN, 'D4_BALLADEER_epochs.mat')); S4 = dropSparseS(T.S, MIN_EP); clear T
    [subj, ia] = unique(S4.subject); S4 = subsetS(S4, ismember(S4.subject, matchSubjects(subj, double(S4.label(ia)), double(S4.age(ia)), double(S4.sex(ia)), 1, SEED0)));
    rowsDef = {'frontal7', 'native'; 'central9', 'native'; 'all19', 'native'; 'all19', 'CAR'};
    VAR = {'full', 'diag', 'offdiag', 'corr'};
    fE = fopen(fullfile(OUT, 'T_stage11_E_table4a.csv'), 'w');
    fprintf(fE, 'cohort,montage,reference,variant,nFeatures,BAL,BAL_sd,CI_lo,CI_hi,AUC,AUC_sd,perm_obs,p_uncorrected,p_maxstat\n');
    cohorts = {'D1_IEEE', S1; 'D4m_BALLADEER', S4};
    XV = cell(2, 16); names = cell(1, 16); RES = cell(2, 16);
    for c = 1:2
        S = cohorts{c, 2}; y = double(S.label(:)); g = double(S.subject(:));
        for rI = 1:4
            chans = MONT.(rowsDef{rI, 1}); if c == 2, chans = cellfun(@(x) mapName(BMAP, x), chans, 'UniformOutput', false); end
            idx = cellfun(@(x) find(strcmpi(S.channels, x), 1), chans); Xr = double(S.X(:, :, idx));
            if strcmp(rowsDef{rI, 2}, 'CAR'), Xr = Xr - mean(Xr, 3, 'omitnan'); end
            Fv = riemannFeatures(Xr); clear Xr
            for v = 1:4
                j = (rI - 1) * 4 + v; XV{c, j} = Fv.(VAR{v}); names{j} = sprintf('%s/%s/%s', rowsDef{rI, 1}, rowsDef{rI, 2}, VAR{v});
                [ms, PS] = cvRunT4(XV{c, j}, y, g, K, R_T4, SEED0); ci = bootBA(PS, N_BOOT, SEED0);
                RES{c, j} = struct('BAL', mean([ms.BAL]), 'sd', std([ms.BAL]), 'ci', ci, 'AUC', mean([ms.AUC]), 'AUCsd', std([ms.AUC]));
                L('  %-14s %-24s BAL %.1f +/- %.1f [%.1f, %.1f] AUC %.3f +/- %.3f', cohorts{c, 1}, names{j}, RES{c, j}.BAL, RES{c, j}.sd, ci(1), ci(2), RES{c, j}.AUC, RES{c, j}.AUCsd);
            end
        end
    end
    % ---- permutation with max-statistic across the 16 variants (D1; optionally D4)
    yC = {double(S1.label(:)), double(S4.label(:))}; gC = {double(S1.subject(:)), double(S4.subject(:))};
    clear S1 S4 cohorts S
    pU = nan(2, 16); pM = nan(2, 16); obsV = nan(2, 16);
    for c = 1:ifelse(E_D4_PERMS, 2, 1)
        y = yC{c}; g = gC{c}; Xc = XV(c, :);
        for j = 1:16, ms = cvRun(Xc{j}, y, g, K, 1, PERM_TREES, 5, SEED0, [], [], []); obsV(c, j) = ms.BAL; end
        ck = fullfile(OUT, sprintf('E_null_%d.mat', c));
        if isfile(ck), Q = load(ck); nullM = Q.nullM; done = Q.done; else, nullM = nan(N_PERM, 16); done = false(N_PERM, 1); end
        [subj, ia] = unique(g); labS = y(ia); [~, loc] = ismember(g, subj);
        L('\n  permutations for %s: %d already done, %d to go', ifelse(c == 1, 'D1', 'D4m'), nnz(done), nnz(~done));
        while any(~done)
            todo = find(~done, E_CHUNK)'; t0 = tic; block = nan(numel(todo), 16);
            parfor qq = 1:numel(todo)
                q = todo(qq); rs = RandStream('mt19937ar', 'Seed', SEED0 + 7000 + q);
                yp = labS(randperm(rs, numel(labS))); yp = yp(loc); row = nan(1, 16);
                for j = 1:16, mq = cvRun(Xc{j}, yp, g, K, 1, PERM_TREES, 5, SEED0 + q, [], [], []); row(j) = mq.BAL; end
                block(qq, :) = row;
            end
            nullM(todo, :) = block; done(todo) = true; save(ck, 'nullM', 'done');
            L('    %d / %d done (%.1f min for this chunk; about %.0f min left)', nnz(done), N_PERM, toc(t0) / 60, toc(t0) / 60 * nnz(~done) / numel(todo));
        end
        mx = max(nullM, [], 2);
        for j = 1:16
            pU(c, j) = (1 + nnz(nullM(:, j) >= obsV(c, j))) / (N_PERM + 1); pM(c, j) = (1 + nnz(mx >= obsV(c, j))) / (N_PERM + 1);
            L('    %-24s statistic %.1f | uncorrected p = %.4f | max-statistic p = %.4f', names{j}, obsV(c, j), pU(c, j), pM(c, j));
        end
        L('    null of the maximum over 16 variants: mean %.1f, 95th %.1f, max %.1f', mean(mx), prctile(mx, 95), max(mx));
    end
    for c = 1:2
        for j = 1:16
            parts = strsplit(names{j}, '/');
            fprintf(fE, '%s,%s,%s,%s,%d,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%.2f,%.4f,%.4f\n', ifelse(c == 1, 'D1_IEEE', 'D4m_BALLADEER'), parts{1}, parts{2}, parts{3}, size(XV{c, j}, 2), ...
                RES{c, j}.BAL, RES{c, j}.sd, RES{c, j}.ci(1), RES{c, j}.ci(2), RES{c, j}.AUC, RES{c, j}.AUCsd, obsV(c, j), pU(c, j), pM(c, j));
        end
    end
    fclose(fE);
end
L('\nSTAGE 11 DONE   %s. Send Stage11_Report.txt and the T_stage11_*.csv files.', datestr(now, 'yyyy-mm-dd HH:MM:SS'));

%% ================================================================================== LOCAL FUNCTIONS
function logline(fid, fmt, varargin), s = sprintf(fmt, varargin{:}); fprintf('%s\n', s); fprintf(fid, '%s\n', s); end
function out = ifelse(c, a, b), if c, out = a; else, out = b; end, end
function n = mapName(M, x), if isKey(M, x), n = M(x); else, n = x; end, end
function v = toNum(x)
    if isnumeric(x) || islogical(x), if isempty(x), v = NaN; else, v = double(x(1)); end
    elseif ischar(x) || isstring(x), v = str2double(strtrim(char(x))); if isempty(v), v = NaN; end
    else, v = NaN; end
end
function s = toStr(x)
    if isempty(x), s = ''; elseif ischar(x), s = strtrim(x); elseif isstring(x), s = strtrim(char(x(1)));
    elseif isnumeric(x) || islogical(x), if all(isnan(double(x(:)))), s = ''; else, s = num2str(x(1)); end
    else, s = ''; end
end
function c = findCol(hdr, cands)
    c = []; for i = 1:numel(cands), c = find(strcmpi(hdr, cands{i}), 1); if ~isempty(c), return; end, end
end
function t = indTokens(s), t = regexp(upper(s), '[A-Z0-9_]+', 'match'); t = t(~strcmp(t, 'NAN')); end
function s = tabStr(c)
    [u, ~, k] = unique(c); n = accumarray(k(:), 1); [~, o] = sort(n, 'descend');
    s = strjoin(arrayfun(@(i) sprintf('"%s"=%d', u{i}, n(i)), o(:)', 'UniformOutput', false), ', ');
end
function crossTab(L, status, ind, statusList)
    for i = 1:numel(statusList)
        m = strcmp(status, statusList{i}); if ~any(m), L('    %-9s none', statusList{i}); continue; end
        L('    %-9s n=%4d : %s', statusList{i}, nnz(m), tabStr(ind(m)));
    end
end
function cmpGroups(L, v, mA, mB, name)
    a = v(mA); b = v(mB); if numel(a) < 3 || numel(b) < 3, L('    %-44s insufficient n', name); return; end
    [~, p] = ttest2(a, b, 'Vartype', 'unequal'); d = (mean(a) - mean(b)) / sqrt((var(a) + var(b)) / 2);
    [~, ~, ~, auc] = perfcurve([ones(numel(a), 1); zeros(numel(b), 1)], [a; b], 1);
    L('    %-44s n=%3d/%3d  d=%+.2f  AUC=%.3f  p=%.2e', name, numel(a), numel(b), d, auc, p);
end
function r = spear(a, b), r = corr(a(:), b(:), 'Type', 'Spearman', 'Rows', 'complete'); end
function p = spearP(a, b), [~, p] = corr(a(:), b(:), 'Type', 'Spearman', 'Rows', 'complete'); end

% ---------- Stage 5 subject table, parsed from the end of each line (text fields may contain commas)
function T = readStage5(path)
    txt = fileread(path); lines = strsplit(strtrim(txt), {'\r\n', '\n'}); n = numel(lines) - 1;
    T.id = cell(n, 1); T.group = cell(n, 1); T.age = nan(n, 1); T.sex = nan(n, 1); T.nEp = nan(n, 1); T.glob = nan(n, 1); T.lp = nan(n, 26); keep = false(n, 1);
    for i = 1:n
        f = strsplit(strtrim(lines{i + 1}), ','); if numel(f) < 33, continue; end
        T.id{i} = strtrim(f{1}); T.group{i} = strtrim(f{2});
        T.lp(i, :) = cellfun(@str2double, f(end-25:end)); T.glob(i) = str2double(f{end-26}); T.nEp(i) = str2double(f{end-27});
        T.sex(i) = str2double(f{end-29}); T.age(i) = str2double(f{end-30}); keep(i) = true;
    end
    T = subsetT5(T, keep);
end
function T = subsetT5(T, m), for fn = fieldnames(T)', T.(fn{1}) = T.(fn{1})(m, :); end, end
function [pos, neg] = matchIdx(posCand, negCand, age, sex, ratio, seed)
    % nearest-age same-sex matching; anchors = the smaller group
    subj = [posCand(:); negCand(:)]; lab = [ones(numel(posCand), 1); zeros(numel(negCand), 1)];
    keep = matchSubjects((1:numel(subj))', lab, age(subj), sex(subj), ratio, seed);
    pos = subj(keep(lab(keep) == 1)); neg = subj(keep(lab(keep) == 0));
end

% ---------- stores
function S = subsetS(S, m)
    S.X = S.X(m, :, :); for fn = {'subject', 'subjectID', 'label', 'age', 'sex'}, if isfield(S, fn{1}), S.(fn{1}) = S.(fn{1})(m, :); end, end
end
function S = dropSparseS(S, minEp)
    [subj, ~, k] = unique(S.subject); cnt = accumarray(k, 1); bad = subj(cnt < minEp); if ~isempty(bad), S = subsetS(S, ~ismember(S.subject, bad)); end
end
function F = loadStore(ROOT, family, dataset)
    F = [];
    switch family
        case {'PSR', 'BandPower', 'LogVar'}
            p = fullfile(ROOT, 'Stage2b_Features', [dataset '_features.mat']); if ~isfile(p), return; end
            T = load(p); G = T.F; switch family, case 'PSR', X = G.psr; case 'BandPower', X = G.bp; case 'LogVar', X = G.logvar; end
        otherwise
            p = fullfile(ROOT, 'Stage8_Features', family, sprintf('%s_%s.mat', dataset, family)); if ~isfile(p), return; end
            T = load(p); G = T.F; X = G.feat;
    end
    F = struct('feat', double(X), 'subject', double(G.subject(:)), 'label', double(G.label(:)), 'age', double(G.age(:)), 'sex', double(G.sex(:)));
end
function F = dropSparse(F, minEp)
    if isempty(F), return; end
    [subj, ~, k] = unique(F.subject); cnt = accumarray(k, 1); bad = subj(cnt < minEp); if isempty(bad), return; end
    m = ~ismember(F.subject, bad); for fn = {'feat', 'subject', 'label', 'age', 'sex'}, F.(fn{1}) = F.(fn{1})(m, :); end
end
function keep = matchSubjects(subj, lab, age, sex, ratio, seed)
    rng(seed);
    if nnz(lab == 1) <= nnz(lab == 0), anchor = find(lab == 1); pool = find(lab == 0); else, anchor = find(lab == 0); pool = find(lab == 1); ratio = 1; end
    anchor = anchor(randperm(numel(anchor))); used = false(size(pool)); chosen = [];
    for i = anchor'
        for r = 1:ratio
            c = find(~used & sex(pool) == sex(i)); if isempty(c), c = find(~used); end; if isempty(c), break; end
            [~, j] = min(abs(age(pool(c)) - age(i))); used(c(j)) = true; chosen(end+1) = pool(c(j)); %#ok<AGROW>
        end
    end
    keep = [subj(anchor); subj(chosen)];
end

% ---------- features
function X = logPower130(S)
    Xe = S.X; nEp = size(Xe, 1); nCh = size(Xe, 3); fs = S.fs; win = hamming(128); X = zeros(nEp, nCh);
    parfor e = 1:nEp
        r = zeros(1, nCh); Z = double(reshape(Xe(e, :, :), size(Xe, 2), nCh));
        for c = 1:nCh
            [P, fr] = pwelch(Z(:, c), win, 64, 256, fs); r(c) = log(trapz(fr(fr >= 1 & fr < 30), P(fr >= 1 & fr < 30)) + eps);
        end
        X(e, :) = r;
    end
end
function F = riemannFeatures(X)
    nEp = size(X, 1); nCh = size(X, 3); [iu, ju] = find(triu(true(nCh))); nF = numel(iu); w = ones(nF, 1); w(iu ~= ju) = sqrt(2);
    full = nan(nEp, nF); corrF = nan(nEp, nF);
    parfor e = 1:nEp
        Z = squeeze(X(e, :, :)); good = ~any(isnan(Z), 1); v = nan(nF, 1); vc = nan(nF, 1);
        if nnz(good) >= 2
            Zg = Z(:, good); ng = nnz(good); C = cov(Zg); C = C + 1e-3 * trace(C) / ng * eye(ng);
            Lg = logmSym(C); fullM = nan(nCh); fullM(good, good) = Lg; v = fullM(sub2ind([nCh nCh], iu, ju)) .* w;
            d = sqrt(diag(C)); R = C ./ (d * d'); R = R + 1e-3 * eye(ng); Lr = logmSym(R); fullR = nan(nCh); fullR(good, good) = Lr; vc = fullR(sub2ind([nCh nCh], iu, ju)) .* w;
        end
        full(e, :) = v'; corrF(e, :) = vc';
    end
    isDiag = (iu == ju)'; F.full = full; F.diag = full(:, isDiag); F.offdiag = full(:, ~isDiag); F.corr = corrF(:, ~isDiag);
end
function Lg = logmSym(C), [V, D] = eig((C + C') / 2); Lg = V * diag(log(max(diag(D), eps))) * V'; end
function E = expmSym(C), [V, D] = eig((C + C') / 2); E = V * diag(exp(diag(D))) * V'; end
function P = powSym(C, a), [V, D] = eig((C + C') / 2); P = V * diag(max(diag(D), eps) .^ a) * V'; end

% ---------- Riemannian re-centring (Zanini et al. 2018)
function A = cohortCov(S, chans, car)
    idx = cellfun(@(x) find(strcmpi(S.channels, x), 1), chans); X = double(S.X(:, :, idx));
    if car, X = X - mean(X, 3); end                       % NaN channel -> whole epoch NaN -> excluded below
    nEp = size(X, 1); n = numel(idx); Cs = nan(n, n, nEp); Rs = Cs; ok = false(nEp, 1);
    for e = 1:nEp
        Z = squeeze(X(e, :, :)); if n == 1, Z = Z(:); end
        if any(isnan(Z(:))), continue; end
        C = cov(Z); C = C + 1e-3 * trace(C) / n * eye(n); d = sqrt(diag(C)); R = C ./ (d * d') + 1e-3 * eye(n);
        Cs(:, :, e) = C; Rs(:, :, e) = R; ok(e) = true;
    end
    A = struct('C', Cs(:, :, ok), 'R', Rs(:, :, ok), 'ok', ok, 'y', double(S.label(ok)), 'g', double(S.subject(ok)), 'n', n);
end
function M = karcherMean(Cs)
    n = size(Cs, 1); N = size(Cs, 3); M = mean(Cs, 3);
    for it = 1:50
        Mh = powSym(M, 0.5); Mih = powSym(M, -0.5); T = zeros(n);
        for i = 1:N, T = T + logmSym(Mih * Cs(:, :, i) * Mih); end
        T = T / N; M = Mh * expmSym(T) * Mh; if norm(T, 'fro') < 1e-8, break; end
    end
end
function V = tangentVec(Cs, M)
    n = size(Cs, 1); [iu, ju] = find(triu(true(n))); w = ones(numel(iu), 1); w(iu ~= ju) = sqrt(2); idx = sub2ind([n n], iu, ju);
    if isempty(M), W = eye(n); else, W = powSym(M, -0.5); end
    V = zeros(size(Cs, 3), numel(iu));
    for i = 1:size(Cs, 3), Lg = logmSym(W * Cs(:, :, i) * W); V(i, :) = (Lg(idx) .* w)'; end
end
function transferBlock(L, fid, A, B, srcName, tgtName, chName, variants, nTrees, seed)
    n = A.n; [iu, ju] = find(triu(true(n))); off = iu ~= ju;
    for v = variants
        if strcmp(v{1}, 'full'), CA = A.C; CB = B.C; sel = true(size(iu)); else, CA = A.R; CB = B.R; sel = off; end
        for al = {'perCohortZ', 'recentred', 'recentred+perCohortZ'}
            if strcmp(al{1}, 'perCohortZ'), VA = tangentVec(CA, []); VB = tangentVec(CB, []);
            else, VA = tangentVec(CA, karcherMean(CA)); VB = tangentVec(CB, karcherMean(CB)); end
            VA = VA(:, sel); VB = VB(:, sel);
            if contains(al{1}, 'Z'), VA = zsc(VA); VB = zsc(VB); end
            [yh, sc] = rfFixed(VA, A.y, VB, nTrees, 5, seed);
            mE = metrics([B.y, yh, sc]); SV = subjectVote(B.g, B.y, yh, sc); mS = metrics(SV(:, 2:4));
            L('  %-14s -> %-14s %-6s %-5s %-22s epoch BAL %.1f AUC %.3f | participant BAL %.1f AUC %.3f MCC %.3f', srcName, tgtName, chName, v{1}, al{1}, mE.BAL, mE.AUC, mS.BAL, mS.AUC, mS.MCC);
            fprintf(fid, '%s,%s,%s,%s,%s,%.2f,%.3f,%.2f,%.3f,%.3f\n', srcName, tgtName, chName, v{1}, al{1}, mE.BAL, mE.AUC, mS.BAL, mS.AUC, mS.MCC);
        end
    end
end
function X = zsc(X), sd = std(X, 0, 1); sd(sd < 1e-12) = 1; X = (X - mean(X, 1)) ./ sd; end

% ---------- evaluation
function [Xtr, Xte] = prepFold(X, tr, te, cv)
    % median imputation (training statistics), optional regression of covariates (training fit), z-scoring
    Xtr = X(tr, :); Xte = X(te, :);
    med = median(Xtr, 1, 'omitnan'); med(isnan(med)) = 0; Xtr = fillNaN(Xtr, med); Xte = fillNaN(Xte, med);
    if ~isempty(cv)
        Atr = [ones(nnz(tr), 1), cv(tr, :)]; Ate = [ones(nnz(te), 1), cv(te, :)]; beta = Atr \ Xtr; Xtr = Xtr - Atr * beta; Xte = Xte - Ate * beta;
    end
    mu = mean(Xtr, 1); sd = std(Xtr, 0, 1); sd(sd < 1e-12) = 1; Xtr = (Xtr - mu) ./ sd; Xte = (Xte - mu) ./ sd;
end
function X = fillNaN(X, med), [ii, jj] = find(isnan(X)); if isempty(ii), return; end; X(sub2ind(size(X), ii, jj)) = med(jj); end
function folds = groupedStratifiedFolds(g, y, K)
    [subj, ia] = unique(g); lab = y(ia); folds = zeros(size(g));
    for c = [0 1], s = subj(lab == c); s = s(randperm(numel(s))); fx = mod((1:numel(s)) - 1, K) + 1; for i = 1:numel(s), folds(g == s(i)) = fx(i); end, end
end
function [ms, PS, othScore] = cvRun(X, y, g, K, R, nTrees, minLeaf, seed, others, cv, othCv)
    % subject-grouped K-fold CV, RF (uniform prior) on all features; participant-level majority vote.
    % others (optional) are scored by every fold model; cv (optional) covariates regressed within folds
    % (coefficients fitted on the training fold and applied to test participants and to others, othCv).
    ms = struct('ACC', {}, 'SEN', {}, 'SPE', {}, 'BAL', {}, 'MCC', {}, 'AUC', {}); PS = cell(R, 1);
    othAcc = zeros(size(others, 1), 1); nOth = 0;
    for r = 1:R
        rng(seed + r); folds = groupedStratifiedFolds(g, y, K); SV = [];
        for f = 1:K
            tr = folds ~= f; te = folds == f; [Xtr, Xte] = prepFold(X, tr, te, cv);
            if ~isempty(others)
                med = median(X(tr, :), 1, 'omitnan'); Xo = fillNaN(others, med); Xt0 = fillNaN(X(tr, :), med);
                if ~isempty(cv), Atr = [ones(nnz(tr), 1), cv(tr, :)]; beta = Atr \ Xt0; Xt0 = Xt0 - Atr * beta; Xo = Xo - [ones(size(Xo, 1), 1), othCv] * beta; end
                mu = mean(Xt0, 1); sd = std(Xt0, 0, 1); sd(sd < 1e-12) = 1; Xo = (Xo - mu) ./ sd;
                [yh, sc, so] = rfFixed(Xtr, y(tr), Xte, nTrees, minLeaf, seed + 100 * r + f, Xo); othAcc = othAcc + so; nOth = nOth + 1;
            else
                [yh, sc] = rfFixed(Xtr, y(tr), Xte, nTrees, minLeaf, seed + 100 * r + f);
            end
            SV = [SV; subjectVote(g(te), y(te), yh, sc)]; %#ok<AGROW>
        end
        SV = sortrows(SV, 1); PS{r} = SV; ms(r) = metrics(SV(:, 2:4));
    end
    if nOth > 0, othScore = othAcc / nOth; else, othScore = []; end
end
function [p, nullB] = permTest(X, y, g, K, nTrees, minLeaf, seed, nPerm, obs, cv, ~)
    [subj, ia] = unique(g); labS = y(ia); [~, loc] = ismember(g, subj); nullB = zeros(nPerm, 1);
    parfor q = 1:nPerm
        rs = RandStream('mt19937ar', 'Seed', seed + 7000 + q); yp = labS(randperm(rs, numel(labS))); yp = yp(loc);
        m = cvRun(X, yp, g, K, 1, nTrees, minLeaf, seed + q, [], cv, []); nullB(q) = m.BAL;
    end
    p = (1 + nnz(nullB >= obs)) / (nPerm + 1);
end
function [ms, PS] = cvRunT4(X, y, g, K, R, seed)
    % exactly the Table 4(a) procedure of Stage 10c: folds rng(seed+rep), RF 100 trees, min leaf 5, seed+rep
    ms = struct('ACC', {}, 'SEN', {}, 'SPE', {}, 'BAL', {}, 'MCC', {}, 'AUC', {}); PS = cell(R, 1);
    for rep = 1:R
        rng(seed + rep); folds = groupedStratifiedFolds(g, y, K); SV = [];
        for f = 1:K
            tr = folds ~= f; te = folds == f; [Xtr, Xte] = prepFold(X, tr, te, []);
            [yh, sc] = rfFixed(Xtr, y(tr), Xte, 100, 5, seed + rep); SV = [SV; subjectVote(g(te), y(te), yh, sc)]; %#ok<AGROW>
        end
        SV = sortrows(SV, 1); PS{rep} = SV; ms(rep) = metrics(SV(:, 2:4));
    end
end
function [ms, PS] = runP3(X, y, g, ageCov, R, K, kInner, Kgrid, noSelBelow, nTrees, maxRows, GRID, seed0)
    % the Stage 9 P3 protocol (RF branch), with optional fold-internal regression of age
    ms = struct('ACC', {}, 'SEN', {}, 'SPE', {}, 'BAL', {}, 'MCC', {}, 'AUC', {}); PS = cell(R, 1); nF = size(X, 2);
    for r = 1:R
        rng(seed0 + r); folds = groupedStratifiedFolds(g, y, K); SV = [];
        for f = 1:K
            tr = folds ~= f; te = folds == f; [Xtr, Xte] = prepFold(X, tr, te, ageCov);
            if nF >= noSelBelow
                order = subjectTRank(Xtr, y(tr), g(tr)); Kb = chooseK(Xtr, y(tr), g(tr), order, Kgrid, kInner, nTrees, maxRows, seed0 + 10 * r + f); sel = order(1:min(Kb, nF));
            else, sel = 1:nF; end
            [yh, sc] = trainPredictRF(Xtr(:, sel), y(tr), g(tr), Xte(:, sel), GRID, nTrees, kInner, seed0 + r, maxRows);
            SV = [SV; subjectVote(g(te), y(te), yh, sc)]; %#ok<AGROW>
        end
        SV = sortrows(SV, 1); PS{r} = SV; ms(r) = metrics(SV(:, 2:4));
    end
end
function order = subjectTRank(X, y, g)
    [~, ~, k] = unique(g); lab = accumarray(k, y, [], @(v) v(1)); M = zeros(max(k), size(X, 2));
    for j = 1:size(X, 2), M(:, j) = accumarray(k, X(:, j), [], @mean); end
    [~, ~, ~, st] = ttest2(M(lab == 1, :), M(lab == 0, :)); t = abs(st.tstat); t(isnan(t)) = 0; [~, order] = sort(t, 'descend');
end
function Kbest = chooseK(X, y, g, order, Kgrid, kInner, nTrees, maxRows, seed)
    rng(seed); [Xs, ys, gs] = stratSub(X, y, g, maxRows); inner = groupedStratifiedFolds(gs, ys, kInner); bal = zeros(size(Kgrid));
    for q = 1:numel(Kgrid)
        sel = order(1:min(Kgrid(q), numel(order))); P = [];
        for f = 1:kInner, tr = inner ~= f; te = inner == f; [yh, sc] = rfFixed(Xs(tr, sel), ys(tr), Xs(te, sel), nTrees, 5, seed); P = [P; ys(te), yh, sc]; end %#ok<AGROW>
        m = metrics(P); bal(q) = m.BAL;
    end
    [~, q] = max(bal); Kbest = Kgrid(q);
end
function [Xs, ys, gs] = stratSub(X, y, g, maxRows)
    n = numel(y); if n <= maxRows, Xs = X; ys = y; gs = g; return; end
    keep = []; for c = [0 1], idx = find(y == c); idx = idx(randperm(numel(idx))); keep = [keep; idx(1:round(maxRows * numel(idx) / n))]; end %#ok<AGROW>
    Xs = X(keep, :); ys = y(keep); gs = g(keep);
end
function [yhat, score] = trainPredictRF(Xtr, ytr, gtr, Xte, GRID, nTrees, kInner, seed, maxRows)
    rng(seed); [XtrG, ytrG, gtrG] = stratSub(Xtr, ytr, gtr, maxRows); inner = groupedStratifiedFolds(gtrG, ytrG, kInner);
    grid = GRID.RF_MinLeaf; bal = zeros(size(grid));
    for gi = 1:numel(grid)
        P = [];
        for f = 1:kInner, tr = inner ~= f; te = inner == f; rng(seed); [yh, sc] = rfFixed(XtrG(tr, :), ytrG(tr), XtrG(te, :), nTrees, grid(gi), seed); P = [P; ytrG(te), yh, sc]; end %#ok<AGROW>
        m = metrics(P); bal(gi) = m.BAL;
    end
    [~, gi] = max(bal); rng(seed); [yhat, score] = rfFixed(Xtr, ytr, Xte, nTrees, grid(gi), seed);
end
function [yhat, score, sOth] = rfFixed(Xtr, ytr, Xte, nTrees, minLeaf, seed, Xoth)
    rng(seed); mdl = TreeBagger(nTrees, Xtr, ytr, 'Method', 'classification', 'MinLeafSize', minLeaf, 'Prior', 'Uniform', 'OOBPrediction', 'off');
    [lab, sc] = predict(mdl, Xte); yhat = double(str2double(lab(:))); score = double(sc(:, strcmp(mdl.ClassNames, '1')));
    sOth = []; if nargin > 6 && ~isempty(Xoth), [~, so] = predict(mdl, Xoth); sOth = double(so(:, strcmp(mdl.ClassNames, '1'))); end
end
function SV = subjectVote(g, y, yhat, score)
    % returns [participant id, true label, voted label, mean score]
    [u, ~, k] = unique(g); yt = accumarray(k, y, [], @(v) v(1)); ms = accumarray(k, score, [], @mean); vote = accumarray(k, yhat, [], @mean);
    yv = double(vote > 0.5); tie = vote == 0.5; yv(tie) = double(ms(tie) > 0.5); SV = [u(:), yt, yv, ms];
end
function m = metrics(P)
    y = P(:, 1); yh = P(:, 2); sc = P(:, 3);
    TP = nnz(y == 1 & yh == 1); TN = nnz(y == 0 & yh == 0); FP = nnz(y == 0 & yh == 1); FN = nnz(y == 1 & yh == 0);
    m.ACC = 100 * (TP + TN) / max(numel(y), 1); m.SEN = 100 * TP / max(TP + FN, 1); m.SPE = 100 * TN / max(TN + FP, 1); m.BAL = (m.SEN + m.SPE) / 2;
    den = sqrt(double(TP + FP) * double(TP + FN) * double(TN + FP) * double(TN + FN)); if den > 0, m.MCC = (TP * TN - FP * FN) / den; else, m.MCC = 0; end
    try, [~, ~, ~, auc] = perfcurve(y, sc, 1); m.AUC = auc; catch, m.AUC = NaN; end
end

% ---------- confidence intervals
function ci = bootBA(PS, nBoot, seed)
    % stratified participant bootstrap of the balanced accuracy averaged over repetitions.
    % PS{r} = [id, y, yhat, score] sorted by id, same participants in every repetition.
    R = numel(PS); y = PS{1}(:, 2); YH = zeros(numel(y), R); for r = 1:R, assert(isequal(PS{r}(:, 1), PS{1}(:, 1))); YH(:, r) = PS{r}(:, 3); end
    i1 = find(y == 1); i0 = find(y == 0); rs = RandStream('mt19937ar', 'Seed', seed + 31); b = zeros(nBoot, 1);
    for q = 1:nBoot
        s1 = i1(randi(rs, numel(i1), numel(i1), 1)); s0 = i0(randi(rs, numel(i0), numel(i0), 1));
        b(q) = 100 * mean((mean(YH(s1, :) == 1, 1) + mean(YH(s0, :) == 0, 1)) / 2);
    end
    ci = prctile(b, [2.5 97.5]);
end
function [lo, hi] = baCI(SEN, SPE, n1, n0)
    se = SEN / 100; sp = SPE / 100; s = 0.5 * sqrt(se * (1 - se) / n1 + sp * (1 - sp) / n0); ba = (se + sp) / 2;
    lo = 100 * max(ba - 1.96 * s, 0); hi = 100 * min(ba + 1.96 * s, 1);
end
function R = readCsvSimple(path)
    R = []; if ~isfile(path), return; end
    txt = fileread(path); lines = strsplit(strtrim(txt), {'\r\n', '\n'}); hdr = strsplit(strtrim(lines{1}), ',');
    vals = cellfun(@(l) strsplit(strtrim(l), ','), lines(2:end), 'UniformOutput', false); vals = vals(cellfun(@numel, vals) == numel(hdr));
    for j = 1:numel(hdr)
        c = cellfun(@(v) strtrim(v{j}), vals, 'UniformOutput', false)'; num = str2double(c);
        isNum = all(~isnan(num) | strcmpi(c, 'nan') | cellfun(@isempty, c)) && any(~isnan(num));
        if isNum, R.(matlab.lang.makeValidName(hdr{j})) = num; else, R.(matlab.lang.makeValidName(hdr{j})) = c; end
    end
end
