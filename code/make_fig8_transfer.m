%% make_fig8_transfer.m
%  Regenerates Figure 8 (cross-cohort transfer, participant-level AUC) only.
%  Phase-space panel now reads the Stage 3b multichannel run (the same source as Table 4(b)),
%  not the old two-channel Stage 3 run. Untested source -> target pairs are drawn white.
%  Reads:  Stage3b T_transfer.csv (phase space, Cz/F4)
%          Stage4_Amplitude\T_stage4_transfer.csv (log power 1-30 Hz, Cz/F4)
%          Stage10_Riemannian\T_stage10.csv (Riemannian full, 19 ch, no re-centring)
%  Writes: Figures\Fig8_transfer.tiff (1200 dpi)

clear; clc; close all;
ROOT = 'C:\Users\Admin\Documents\WROK_WORK_WORK\Next_phase_Mental_Disorders\3_Problem_3_ADHD_ThreeDatasets+Paper';
OUT = fullfile(ROOT, 'Figures'); if ~isfolder(OUT), mkdir(OUT); end
set(groot, 'defaultAxesFontName', 'Arial', 'defaultAxesFontSize', 8, 'defaultTextFontName', 'Arial', 'defaultTextFontSize', 8, 'defaultAxesLineWidth', 0.6);

%% ---------------- locate the Stage 3b transfer file (same source as Table 4(b))
cand = {'Stage3b_Results', 'Stage3b_Quick', 'Stage3b', 'Stage3b_Quick_Results'};
p3b = '';
for i = 1:numel(cand)
    f = fullfile(ROOT, cand{i}, 'T_transfer.csv'); if isfile(f), p3b = f; break; end
end
if isempty(p3b)
    d = dir(fullfile(ROOT, 'Stage3b*', 'T_transfer.csv'));
    if isempty(d), error('Stage 3b T_transfer.csv not found under %s. Set p3b by hand.', ROOT); end
    p3b = fullfile(d(1).folder, d(1).name);
end
fprintf('Phase-space transfer read from: %s\n', p3b);

%% ---------------- fill the three matrices (rows = training cohort, columns = test cohort)
names = {'D1 IEEE', 'D2 TDBRAIN', 'D3 Mendeley', 'D4 BALLADEER'};
keys  = {'D1_IEEE', 'D2m_TDBRAIN', 'D3_MENDELEY', 'D4m_BALLADEER'};
sets  = {'Phase space (Cz, F4)', 'Log power (Cz, F4)', 'Riemannian (19 ch)'};
Mx = nan(4, 4, 3);

T3 = readCsv(p3b);
for r = 1:numel(T3.rows)
    R = T3.rows{r}; a = find(strcmp(keys, strrep(R.train, '_matched', ''))); b = find(strcmp(keys, strrep(R.test, '_matched', '')));
    if ~isempty(a) && ~isempty(b), Mx(a, b, 1) = str2double(R.subject_AUC); end
end
T4 = readCsv(fullfile(ROOT, 'Stage4_Amplitude', 'T_stage4_transfer.csv'));
for r = 1:numel(T4.rows)
    R = T4.rows{r};
    if strcmp(R.featureset, 'LV_1_30')
        a = find(strcmp(keys, R.train)); b = find(strcmp(keys, R.test));
        if ~isempty(a) && ~isempty(b), Mx(a, b, 2) = str2double(R.subject_AUC); end
    end
end
T10 = readCsv(fullfile(ROOT, 'Stage10_Riemannian', 'T_stage10.csv'));
for r = 1:numel(T10.rows)
    R = T10.rows{r};
    if startsWith(R.experiment, 'transfer_perDataset') && strcmp(R.variant, 'full')
        if strcmp(R.cohort, 'IEEE->BALLADEER'), Mx(1, 4, 3) = str2double(R.AUC);
        elseif strcmp(R.cohort, 'BALLADEER->IEEE'), Mx(4, 1, 3) = str2double(R.AUC); end
    end
end

%% ---------------- check against Table 4(b) before drawing (stops if the wrong run is read)
chk = {1, 2, 3, 0.937; 1, 3, 2, 0.606; 1, 2, 1, 0.551; 1, 3, 1, 0.369; 1, 1, 2, 0.381; 1, 1, 3, 0.066; ...
       2, 2, 3, 0.145; 2, 3, 2, 0.336; 3, 1, 4, 0.534; 3, 4, 1, 0.555};
for i = 1:size(chk, 1)
    s = chk{i, 1}; a = chk{i, 2}; b = chk{i, 3}; v = Mx(a, b, s);
    if isnan(v) || abs(v - chk{i, 4}) > 0.0015
        error('Panel %d, %s -> %s: read %.3f, Table 4(b) has %.3f. Wrong source file.', s, names{a}, names{b}, v, chk{i, 4});
    end
end
fprintf('All 10 values match Table 4(b).\n');

%% ---------------- draw
fig = figure('Units', 'centimeters', 'Position', [2 2 17 5.8], 'Color', 'w');
for s = 1:3
    ax = subplot(1, 3, s);
    h = imagesc(Mx(:, :, s), [0 1]); set(h, 'AlphaData', ~isnan(Mx(:, :, s)));   % untested pairs transparent (white)
    set(ax, 'Color', 'w'); colormap(ax, parula); axis square; hold on
    for g = 0.5:1:4.5, plot([g g], [0.5 4.5], 'Color', [0.8 0.8 0.8], 'LineWidth', 0.4); plot([0.5 4.5], [g g], 'Color', [0.8 0.8 0.8], 'LineWidth', 0.4); end
    set(ax, 'XTick', 1:4, 'XTickLabel', names, 'XTickLabelRotation', 30, 'YTick', 1:4, 'YTickLabel', names, 'TickLength', [0 0]);
    xlabel('Test cohort'); if s == 1, ylabel('Training cohort'); end; title(sets{s});
    for a = 1:4, for b = 1:4
        v = Mx(a, b, s);
        if ~isnan(v), text(b, a, sprintf('%.2f', v), 'HorizontalAlignment', 'center', 'FontSize', 7, 'Color', ifelse(v > 0.6, 'k', 'w')); end
    end, end
end
cb = colorbar('Position', [0.93 0.2 0.015 0.6]); cb.Label.String = 'Participant-level AUC'; caxis([0 1]);
exportPair(fig, fullfile(OUT, 'Fig8_transfer'));
fprintf('Done.\n');

%% ======================================================== LOCAL FUNCTIONS
function out = ifelse(c, a, b), if c, out = a; else, out = b; end, end
function exportPair(fig, base)
    set(fig, 'PaperUnits', 'centimeters', 'PaperPositionMode', 'auto', 'InvertHardcopy', 'off');
    print(fig, [base '.tiff'], '-dtiff', '-r1200');
    fprintf('  saved %s.tiff (1200 dpi)\n', base);
end
function C = readCsv(p)
    txt = strrep(fileread(p), '"', ''); lines = strsplit(strtrim(txt), {'\r\n', '\n'}); hdr = strsplit(lines{1}, ',');
    rows = {};
    for i = 2:numel(lines)
        if isempty(strtrim(lines{i})), continue; end
        v = strsplit(lines{i}, ',', 'CollapseDelimiters', false); if numel(v) < numel(hdr), v(end+1:numel(hdr)) = {''}; end
        r = struct(); for j = 1:numel(hdr), r.(matlab.lang.makeValidName(hdr{j})) = v{j}; end; r.values = v; rows{end+1} = r; %#ok<AGROW>
    end
    C.header = hdr; C.rows = rows;
end
