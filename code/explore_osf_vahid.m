%% explore_osf_vahid.m
%  Deep recursive exploration of the OSF / Vahid et al. 2019 dataset folder.
%  Walks every sub-folder to the last file, inspects every file by type,
%  and writes:
%     Dataset_Exploration_Report.txt   (human-readable, send this to Claude)
%     File_Inventory.xlsx              (one row per file)
%
%  Usage: set ROOT below (or leave as is), run.  Nothing is modified.
%  Tested logic for R2019b+.  Local functions are at the end of the file.

clear; clc;

ROOT = 'C:\Users\Admin\Documents\WROK_WORK_WORK\Next_phase_Mental_Disorders\3_Problem_3_ADHD_ThreeDatasets+Paper\Dataset5_OSF_Vahid\data';

% --- limits so the report stays readable and the run stays fast ---------
MAX_ENTRIES_PER_DIR   = 40;      % tree listing: show at most this many entries per folder
MAX_CELL_ELEMS        = 20;      % how many cells of a cell array to describe individually
MAX_STRUCT_ELEMS      = 8;       % how many elements of a struct array to describe
MAX_DEPTH             = 6;       % recursion depth inside a .mat variable
MAX_MAT_LOAD_MB       = 3000;    % .mat files bigger than this are described with whos only
MAX_TEXT_LINES_SHOWN  = 5;       % first N lines printed for text-like files
MAX_LINE_COUNT_MB     = 500;     % count lines only for text files smaller than this
BIG_FOLDER_FILES      = 400;     % top-level folders with more files than this are SAMPLED
SAMPLE_PER_EXT        = 10;       % ... at most this many files per extension are opened there
ALWAYS_FULL_EXT       = {'.mat', '.xlsx', '.xls', '.docx', '.ced', '.m'};

% ------------------------------------------------------------------------
assert(isfolder(ROOT), 'ROOT folder not found: %s', ROOT);
reportFile = fullfile(ROOT, 'OSF_Exploration_Report.txt');
invFile    = fullfile(ROOT, 'OSF_File_Inventory.xlsx');
fid = fopen(reportFile, 'w', 'n', 'UTF-8');
assert(fid > 0, 'Cannot open report file for writing.');
cleanupObj = onCleanup(@() fclose(fid));

L = @(varargin) logline(fid, varargin{:});   % print to screen + file

L('==========================================================================');
L('OSF / VAHID 2019 DATASET EXPLORATION REPORT');
L('Root   : %s', ROOT);
L('Date   : %s', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
L('MATLAB : %s', version);
L('==========================================================================');

%% 1. Full recursive inventory --------------------------------------------
L('\n[1] Collecting inventory (this can take a minute on large folders)...');
allEntries = dir(fullfile(ROOT, '**', '*'));
allEntries = allEntries(~ismember({allEntries.name}, {'.', '..'}));
isDir  = [allEntries.isdir];
dirs   = allEntries(isDir);
files  = allEntries(~isDir);

% exclude the report files themselves
selfNames = {'OSF_Exploration_Report.txt', 'OSF_File_Inventory.xlsx'};
files = files(~ismember({files.name}, selfNames));
files = files(~strcmpi({files.name}, '.DS_Store'));

nFiles = numel(files); nDirs = numel(dirs);
totalBytes = sum([files.bytes]);
L('    Folders : %d', nDirs);
L('    Files   : %d', nFiles);
L('    Total   : %.2f GB', totalBytes / 1e9);

% extension statistics
exts = cell(nFiles, 1);
for i = 1:nFiles
    [~, ~, e] = fileparts(files(i).name);
    exts{i} = lower(e);
end
[uExt, ~, ic] = unique(exts);
L('\n    Files by extension:');
for k = 1:numel(uExt)
    m = ic == k;
    e = uExt{k}; if isempty(e), e = '(no ext)'; end
    L('      %-12s %6d files   %10.2f MB', e, nnz(m), sum([files(m).bytes]) / 1e6);
end

% top-level folder statistics (these are presumably the datasets)
L('\n    Top-level folders (dataset candidates):');
top = dir(ROOT); top = top([top.isdir] & ~ismember({top.name}, {'.', '..'}));
for k = 1:numel(top)
    sub = dir(fullfile(ROOT, top(k).name, '**', '*'));
    sub = sub(~[sub.isdir]);
    L('      %-45s %6d files   %10.2f MB', top(k).name, numel(sub), sum([sub.bytes]) / 1e6);
end
looseTop = dir(ROOT); looseTop = looseTop(~[looseTop.isdir] & ~ismember({looseTop.name}, selfNames));
if ~isempty(looseTop)
    L('    Loose files directly in ROOT: %d', numel(looseTop));
end

% empty folders
L('\n    Empty folders:');
nEmpty = 0;
for k = 1:nDirs
    d = fullfile(dirs(k).folder, dirs(k).name);
    c = dir(d); c = c(~ismember({c.name}, {'.', '..'}));
    if isempty(c), L('      %s', relpath(d, ROOT)); nEmpty = nEmpty + 1; end
end
if nEmpty == 0, L('      (none)'); end

% archives that may still need extraction
archMask = ismember(exts, {'.zip', '.rar', '.7z', '.gz', '.tar', '.tgz'});
L('\n    Archives present (need extracting before use):');
if any(archMask)
    idx = find(archMask);
    for k = idx'
        L('      %s   (%.1f MB)', relpath(fullfile(files(k).folder, files(k).name), ROOT), files(k).bytes / 1e6);
    end
else
    L('      (none)');
end

% file names that commonly break loaders
badMask = cellfun(@(s) any(isspace(s)) || any(s == '+') || any(s == '#') || any(s == '&') || any(s > 127), {files.name});
L('\n    File names with spaces / special / non-ASCII characters: %d', nnz(badMask));

%% 2. Folder tree ----------------------------------------------------------
L('\n[2] FOLDER TREE (max %d entries shown per folder)', MAX_ENTRIES_PER_DIR);
L('--------------------------------------------------------------------------');
printTree(fid, ROOT, 0, MAX_ENTRIES_PER_DIR, selfNames);

%% 3. File-by-file inspection ---------------------------------------------
L('\n[3] FILE-BY-FILE INSPECTION');
L('--------------------------------------------------------------------------');

inv = table('Size', [nFiles 8], ...
    'VariableTypes', {'string', 'string', 'string', 'double', 'string', 'string', 'string', 'string'}, ...
    'VariableNames', {'TopFolder', 'RelativePath', 'Extension', 'SizeMB', 'Type', 'Summary', 'MatVariables', 'Note'});

% sort files so that each dataset's files are reported together
[~, order] = sort(lower(fullfile({files.folder}, {files.name})));
files = files(order); exts = exts(order);
nFiles = numel(files);
inv = inv(1:nFiles, :);

% decide which files get opened (big folders are sampled per extension)
openMask = true(nFiles, 1);
topOf = cell(nFiles, 1);
for i = 1:nFiles
    rp = relpath(fullfile(files(i).folder, files(i).name), ROOT);
    parts = strsplit(rp, filesep);
    if numel(parts) > 1, topOf{i} = parts{1}; else, topOf{i} = '(root)'; end
end
uTops = unique(topOf);
for t = 1:numel(uTops)
    m = strcmp(topOf, uTops{t});
    if nnz(m) > BIG_FOLDER_FILES
        idx = find(m);
        for k = 1:numel(uExt)
            e = uExt{k};
            if ismember(e, ALWAYS_FULL_EXT), continue; end
            sel = idx(strcmp(exts(idx), e));
            if numel(sel) > SAMPLE_PER_EXT
                % spread the sample across the folder (first, middle, last)
                pick = unique(round(linspace(1, numel(sel), SAMPLE_PER_EXT)));
                openMask(sel) = false; openMask(sel(pick)) = true;
            end
        end
        L('    Folder "%s" has %d files -> sampling %d per extension (all %s opened).', ...
          uTops{t}, nnz(m), SAMPLE_PER_EXT, strjoin(ALWAYS_FULL_EXT, ' '));
    end
end

for i = 1:nFiles
    f = files(i);
    fp = fullfile(f.folder, f.name);
    rp = relpath(fp, ROOT);
    ext = exts{i};
    parts = strsplit(rp, filesep);
    if numel(parts) > 1, topName = parts{1}; else, topName = '(root)'; end

    inv.TopFolder(i)    = topName;
    inv.RelativePath(i) = rp;
    inv.Extension(i)    = ext;
    inv.SizeMB(i)       = f.bytes / 1e6;

    if ~openMask(i)
        inv.Type(i) = "not opened (sampled folder)"; continue;
    end
    L('\n--- [%d/%d] %s   (%.2f MB)', i, nFiles, rp, f.bytes / 1e6);

    try
        switch ext
            case '.mat'
                inv.Type(i) = "mat";
                [summ, vars, note] = inspectMat(fid, fp, f.bytes, MAX_MAT_LOAD_MB, MAX_CELL_ELEMS, MAX_STRUCT_ELEMS, MAX_DEPTH);
                inv.Summary(i) = summ; inv.MatVariables(i) = vars; inv.Note(i) = note;

            case {'.csv', '.txt', '.tsv', '.dat', '.asc', '.md', '.log', '.m', '.py', '.json', '.bib', '.ris', '.ced', '.loc', '.locs', '.elp', '.vhdr', '.vmrk', '.r', '.rmd', '.yml', '.yaml', '.cfg', '.ini'}
                inv.Type(i) = "text";
                if strcmp(ext, '.json')
                    [summ, note] = inspectJson(fid, fp, MAX_DEPTH);
                else
                    [summ, note] = inspectText(fid, fp, f.bytes, MAX_TEXT_LINES_SHOWN, MAX_LINE_COUNT_MB);
                end
                inv.Summary(i) = summ; inv.Note(i) = note;

            case {'.xlsx', '.xls', '.xlsm'}
                inv.Type(i) = "excel";
                [summ, note] = inspectExcel(fid, fp);
                inv.Summary(i) = summ; inv.Note(i) = note;

            case {'.edf', '.bdf'}
                inv.Type(i) = "edf";
                [summ, note] = inspectEdf(fid, fp);
                inv.Summary(i) = summ; inv.Note(i) = note;

            case {'.set', '.fdt'}
                inv.Type(i) = "eeglab";
                if strcmp(ext, '.set')
                    [summ, vars, note] = inspectMat(fid, fp, f.bytes, MAX_MAT_LOAD_MB, MAX_CELL_ELEMS, MAX_STRUCT_ELEMS, 3);
                    inv.Summary(i) = summ; inv.MatVariables(i) = vars; inv.Note(i) = note;
                else
                    L('    EEGLAB .fdt binary companion of a .set file (float32 samples).');
                    inv.Summary(i) = "EEGLAB .fdt binary";
                end

            case {'.zip', '.rar', '.7z', '.gz', '.tar', '.tgz'}
                inv.Type(i) = "archive";
                inv.Summary(i) = "ARCHIVE - extract before use";
                inv.Note(i) = "not opened";
                L('    Archive. Extract it and re-run this script.');

            case {'.pdf', '.docx', '.doc', '.pptx'}
                inv.Type(i) = "document";
                inv.Summary(i) = "document (not opened)";
                L('    Document file, not opened.');

            case {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.fig', '.svg', '.emf'}
                inv.Type(i) = "image";
                inv.Summary(i) = "image / figure";
                L('    Image or figure file.');

            case {'.eeg', '.raw', '.cnt', '.egi', '.bin'}
                inv.Type(i) = "eeg-binary";
                inv.Summary(i) = "binary EEG data (header is in a companion .vhdr/.vmrk or format-specific)";
                L('    Binary EEG file; see companion header for format, channels and sampling rate.');
            case {'.npy', '.npz', '.pkl', '.h5', '.hdf5'}
                inv.Type(i) = "python/hdf5";
                if any(strcmp(ext, {'.h5', '.hdf5'}))
                    [summ, note] = inspectH5(fid, fp);
                    inv.Summary(i) = summ; inv.Note(i) = note;
                else
                    inv.Summary(i) = "Python binary (needs Python or conversion)";
                    L('    Python binary file - cannot be read natively in MATLAB.');
                end

            otherwise
                inv.Type(i) = "other";
                inv.Summary(i) = "unknown type";
                L('    Unknown/unhandled extension - listed only.');
        end
    catch ME
        inv.Note(i) = "ERROR: " + string(ME.message);
        L('    !! ERROR while inspecting: %s', ME.message);
    end
end

%% 4. Cross-dataset quick summary ------------------------------------------
L('\n[4] QUICK SUMMARY PER TOP-LEVEL FOLDER');
L('--------------------------------------------------------------------------');
uTop = unique(inv.TopFolder);
for k = 1:numel(uTop)
    m = inv.TopFolder == uTop(k);
    L('\n  %s', uTop(k));
    L('    files: %d   size: %.2f MB', nnz(m), sum(inv.SizeMB(m)));
    ty = inv.Type(m); [uT, ~, it] = unique(ty);
    for t = 1:numel(uT)
        L('      %-12s %d', uT(t), nnz(it == t));
    end
    nErr = nnz(startsWith(inv.Note(m), "ERROR"));
    if nErr > 0, L('    !! %d file(s) raised errors - see section 3', nErr); end
end

%% 5. Save inventory ------------------------------------------------------
try
    writetable(inv, invFile);
    L('\nInventory written : %s', invFile);
catch ME
    invCsv = strrep(invFile, '.xlsx', '.csv');
    writetable(inv, invCsv);
    L('\nInventory written (CSV fallback, %s): %s', ME.message, invCsv);
end
L('Report written    : %s', reportFile);
L('\nDONE. Send Dataset_Exploration_Report.txt (and the inventory) for the next step.');

%% ========================================================================
%  LOCAL FUNCTIONS
%% ========================================================================
function logline(fid, fmt, varargin)
    s = sprintf(fmt, varargin{:});
    fprintf('%s\n', s);
    fprintf(fid, '%s\n', s);
end

function r = relpath(p, root)
    r = strrep(p, [root filesep], '');
    if strcmp(r, root), r = '.'; end
end

function printTree(fid, d, depth, maxEntries, selfNames)
    c = dir(d); c = c(~ismember({c.name}, [{'.', '..'} selfNames]));
    % folders first, then files
    c = [c([c.isdir]); c(~[c.isdir])];
    ind = repmat('    ', 1, depth);
    n = numel(c);
    shown = min(n, maxEntries);
    % collapse BIDS-style sibling folders (sub-*, ses-*) : show first 3 only
    nm = {c.name};
    bidsMask = [c.isdir] & (startsWith(nm, 'sub-') | startsWith(nm, 'ses-'));
    if nnz(bidsMask) > 6
        keep = find(bidsMask); keepShow = keep(1:3);
        logline(fid, '%s[%d sibling folders like "%s" ... "%s" - showing first 3]', ind, nnz(bidsMask), nm{keep(1)}, nm{keep(end)});
        c = c([keepShow, find(~bidsMask)]);
        n = numel(c); shown = min(n, maxEntries);
    end
    for k = 1:shown
        if c(k).isdir
            sub = dir(fullfile(c(k).folder, c(k).name, '**', '*')); sub = sub(~[sub.isdir]);
            logline(fid, '%s[DIR] %s   (%d files, %.1f MB)', ind, c(k).name, numel(sub), sum([sub.bytes]) / 1e6);
            printTree(fid, fullfile(c(k).folder, c(k).name), depth + 1, maxEntries, selfNames);
        else
            logline(fid, '%s      %s   (%.2f MB)', ind, c(k).name, c(k).bytes / 1e6);
        end
    end
    if n > shown
        logline(fid, '%s      ... %d more entries not listed', ind, n - shown);
    end
end

% ------------------------------------------------------------------------
function [summ, vars, note] = inspectMat(fid, fp, bytes, maxLoadMB, maxCell, maxStruct, maxDepth)
    note = ""; vars = "";
    try
        w = whos('-file', fp);
    catch ME
        summ = "cannot read (" + string(ME.message) + ")"; note = "not a valid MAT file?";
        logline(fid, '    !! whos failed: %s', ME.message);
        return;
    end
    if isempty(w)
        summ = "empty MAT file"; logline(fid, '    (no variables)'); return;
    end
    names = {w.name};
    vars = string(strjoin(names, ', '));
    logline(fid, '    Variables (%d):', numel(w));
    for k = 1:numel(w)
        logline(fid, '      %-25s %-10s %-22s %10.2f MB', w(k).name, w(k).class, mat2str(w(k).size), w(k).bytes / 1e6);
    end
    summ = sprintf('%d vars: %s', numel(w), strjoin(cellfun(@(n, c, s) sprintf('%s[%s %s]', n, c, strjoin(string(s), 'x')), names, {w.class}, {w.size}, 'UniformOutput', false), '; '));
    summ = string(summ);

    if bytes / 1e6 > maxLoadMB
        note = "large file - contents described from whos only";
        logline(fid, '    File larger than %d MB - not loaded in full.', maxLoadMB);
        return;
    end
    try
        S = load(fp);
    catch ME
        note = "load failed: " + string(ME.message);
        logline(fid, '    !! load failed: %s', ME.message);
        return;
    end
    fn = fieldnames(S);
    for k = 1:numel(fn)
        describeVar(fid, S.(fn{k}), fn{k}, 6, 1, maxCell, maxStruct, maxDepth);
    end
end

function describeVar(fid, v, name, indent, depth, maxCell, maxStruct, maxDepth)
    ind = repmat(' ', 1, indent);
    sz = size(v); szs = strjoin(string(sz), 'x');
    if depth > maxDepth
        logline(fid, '%s%s : %s %s  (max depth reached)', ind, name, class(v), szs); return;
    end
    if iscell(v)
        logline(fid, '%s%s : cell %s', ind, name, szs);
        n = numel(v);
        % summarise cell content classes/sizes
        cls = cellfun(@class, v(:), 'UniformOutput', false);
        [uc, ~, ic] = unique(cls);
        for u = 1:numel(uc)
            logline(fid, '%s  contains %d x %s', ind, nnz(ic == u), uc{u});
        end
        show = min(n, maxCell);
        for k = 1:show
            sub = ind2subStr(sz, k);
            describeVar(fid, v{k}, sprintf('%s{%s}', name, sub), indent + 2, depth + 1, maxCell, maxStruct, maxDepth);
        end
        if n > show
            % still report size pattern of the remaining cells
            rest = v(show + 1:end);
            szAll = cellfun(@(x) mat2str(size(x)), rest(:), 'UniformOutput', false);
            [us, ~, is] = unique(szAll);
            logline(fid, '%s  ... %d more cells; size patterns:', ind, n - show);
            for u = 1:numel(us)
                logline(fid, '%s      %s  x%d', ind, us{u}, nnz(is == u));
            end
        end
    elseif isstruct(v)
        f = fieldnames(v);
        logline(fid, '%s%s : struct %s with %d fields: %s', ind, name, szs, numel(f), strjoin(f', ', '));
        n = numel(v); show = min(n, maxStruct);
        for e = 1:show
            if n > 1, logline(fid, '%s  element %d:', ind, e); end
            for k = 1:numel(f)
                describeVar(fid, v(e).(f{k}), f{k}, indent + 4, depth + 1, maxCell, maxStruct, maxDepth);
            end
        end
        if n > show, logline(fid, '%s  ... %d more struct elements', ind, n - show); end
    elseif istable(v)
        logline(fid, '%s%s : table %d rows x %d cols; vars: %s', ind, name, height(v), width(v), strjoin(v.Properties.VariableNames, ', '));
        try
            logline(fid, '%s  first rows:', ind);
            disp(head(v, 3));
            t = evalc('disp(head(v,3))'); fprintf(fid, '%s\n', t);
        catch, end
    elseif isnumeric(v) || islogical(v)
        if isempty(v)
            logline(fid, '%s%s : %s %s  (empty)', ind, name, class(v), szs); return;
        end
        d = double(v(:));
        nNan = nnz(isnan(d)); nInf = nnz(isinf(d));
        d = d(~isnan(d) & ~isinf(d));
        if isempty(d)
            logline(fid, '%s%s : %s %s  all NaN/Inf', ind, name, class(v), szs); return;
        end
        if numel(d) > 2e6, d = d(1:2e6); note = ' (stats on first 2e6 values)'; else, note = ''; end
        % constant / integer-valued / range checks
        isInt = all(d == round(d));
        logline(fid, '%s%s : %s %s  min=%.4g max=%.4g mean=%.4g std=%.4g  NaN=%d Inf=%d%s%s', ...
            ind, name, class(v), szs, min(d), max(d), mean(d), std(d), nNan, nInf, ...
            ternary(isInt, '  [integer-valued]', ''), note);
        if isInt && numel(unique(d)) <= 20
            u = unique(d);
            cnt = arrayfun(@(x) nnz(d == x), u);
            logline(fid, '%s  unique values: %s   counts: %s', ind, mat2str(u'), mat2str(cnt'));
        end
        if isvector(v) && numel(v) <= 20
            logline(fid, '%s  values: %s', ind, mat2str(double(v), 5));
        end
    elseif ischar(v)
        s = v(:)'; if numel(s) > 200, s = [s(1:200) '...']; end
        logline(fid, '%s%s : char %s  "%s"', ind, name, szs, strrep(s, newline, ' '));
    elseif isstring(v)
        s = strjoin(v(:)', ' | '); if strlength(s) > 200, s = extractBefore(s, 200) + "..."; end
        logline(fid, '%s%s : string %s  %s', ind, name, szs, s);
    else
        logline(fid, '%s%s : %s %s', ind, name, class(v), szs);
    end
end

function s = ind2subStr(sz, k)
    if numel(sz) == 2 && (sz(1) == 1 || sz(2) == 1)
        s = num2str(k);
    else
        c = cell(1, numel(sz)); [c{:}] = ind2sub(sz, k);
        s = strjoin(string([c{:}]), ',');
    end
end

function out = ternary(c, a, b)
    if c, out = a; else, out = b; end
end

% ------------------------------------------------------------------------
function [summ, note] = inspectText(fid, fp, bytes, nShow, maxCountMB)
    note = "";
    f2 = fopen(fp, 'r'); c2 = onCleanup(@() fclose(f2));
    lines = cell(nShow, 1); n = 0;
    while n < nShow
        t = fgetl(f2); if ~ischar(t), break; end
        n = n + 1; lines{n} = t;
    end
    lines = lines(1:n);
    logline(fid, '    First %d line(s):', n);
    for k = 1:n
        t = lines{k}; if numel(t) > 220, t = [t(1:220) ' ...']; end
        logline(fid, '      | %s', t);
    end
    if n == 0, summ = "empty text file"; return; end
    % delimiter guess and column count from first two lines
    cands = {',', sprintf('\t'), ';', ' '}; bestD = ','; bestN = 0;
    for k = 1:numel(cands)
        nc = numel(strsplit(lines{1}, cands{k}));
        if nc > bestN, bestN = nc; bestD = cands{k}; end
    end
    dname = bestD; if strcmp(dname, sprintf('\t')), dname = 'TAB'; elseif strcmp(dname, ' '), dname = 'SPACE'; end
    % line count
    if bytes / 1e6 <= maxCountMB
        frewind(f2); nLines = 0; chunk = 1e6;
        while true
            buf = fread(f2, chunk, 'uint8=>uint8');
            if isempty(buf), break; end
            nLines = nLines + nnz(buf == 10);
        end
        summ = sprintf('%d lines, ~%d columns (delim %s)', nLines, bestN, dname);
    else
        summ = sprintf('large text file (~%d columns, delim %s), lines not counted', bestN, dname);
    end
    % try to detect a header row (non-numeric first line, numeric second)
    if n >= 2
        firstNum = ~isempty(str2num(strrep(lines{1}, bestD, ' '))); %#ok<ST2NM>
        secondNum = ~isempty(str2num(strrep(lines{2}, bestD, ' '))); %#ok<ST2NM>
        if ~firstNum && secondNum, note = "header row present"; elseif firstNum, note = "no header row"; end
    end
    summ = string(summ);
    logline(fid, '    %s  %s', summ, note);
end

function [summ, note] = inspectJson(fid, fp, maxDepth)
    note = "";
    try
        txt = fileread(fp);
        J = jsondecode(txt);
        logline(fid, '    JSON decoded. Top-level class: %s', class(J));
        describeVar(fid, J, 'json', 6, 1, 8, 3, maxDepth);
        summ = "JSON (" + class(J) + ")";
    catch ME
        summ = "JSON (decode failed)"; note = string(ME.message);
        logline(fid, '    !! jsondecode failed: %s', ME.message);
    end
end

function [summ, note] = inspectExcel(fid, fp)
    note = "";
    try
        sh = sheetnames(fp);
    catch
        [~, sh] = xlsfinfo(fp);
    end
    logline(fid, '    Sheets (%d): %s', numel(sh), strjoin(string(sh), ', '));
    parts = strings(0);
    for k = 1:numel(sh)
        try
            C = readcell(fp, 'Sheet', sh{k});
            logline(fid, '      [%s] %d rows x %d cols', sh{k}, size(C, 1), size(C, 2));
            r = min(4, size(C, 1));
            for rr = 1:r
                row = C(rr, 1:min(end, 20));
                row = cellfun(@(x) char(string(x)), row, 'UniformOutput', false);
                logline(fid, '        | %s', strjoin(row, ' | '));
            end
            % column-wise summary: unique values for categorical-looking columns
            if size(C, 1) > 5
                logline(fid, '      Column summary (header = row 1):');
                for cc = 1:size(C, 2)
                    hdrName = char(string(C{1, cc}));
                    col = C(2:end, cc);
                    isMissingCell = cellfun(@(x) (isnumeric(x) && (isempty(x) || all(isnan(x)))) || (ischar(x) && isempty(x)) || isa(x, 'missing'), col);
                    col = col(~isMissingCell);
                    if isempty(col), logline(fid, '        %-28s all empty', hdrName); continue; end
                    strCol = cellfun(@(x) char(string(x)), col, 'UniformOutput', false);
                    [u, ~, iu] = unique(strCol);
                    if numel(u) <= 40
                        cnt = accumarray(iu, 1);
                        [cnt, o] = sort(cnt, 'descend'); u = u(o);
                        pairs = arrayfun(@(q) sprintf('%s=%d', u{q}, cnt(q)), 1:numel(u), 'UniformOutput', false);
                        logline(fid, '        %-28s %d unique, %d missing: %s', hdrName, numel(u), nnz(isMissingCell), strjoin(pairs, ', '));
                    else
                        nums = str2double(strCol);
                        if all(~isnan(nums))
                            logline(fid, '        %-28s numeric, %d values, min=%g max=%g mean=%.3g, %d missing', hdrName, numel(nums), min(nums), max(nums), mean(nums), nnz(isMissingCell));
                        else
                            logline(fid, '        %-28s %d unique text values, %d missing (e.g. %s)', hdrName, numel(u), nnz(isMissingCell), strjoin(u(1:min(3, end))', ', '));
                        end
                    end
                end
            end
            parts(end + 1) = sprintf('%s:%dx%d', sh{k}, size(C, 1), size(C, 2)); %#ok<AGROW>
        catch ME
            logline(fid, '      [%s] could not read: %s', sh{k}, ME.message);
        end
    end
    summ = strjoin(parts, '; ');
end

function [summ, note] = inspectEdf(fid, fp)
    % Manual EDF/BDF header parser (BDF = BioSemi 24-bit, same header layout,
    % first byte 0xFF followed by "BIOSEMI"). Works without any toolbox.
    note = "";
    f2 = fopen(fp, 'r'); c2 = onCleanup(@() fclose(f2));
    raw = fread(f2, 256, 'uint8=>uint8')';
    if numel(raw) < 256
        summ = "file too short for EDF/BDF header"; note = "corrupt or encrypted";
        logline(fid, '    !! %s', summ); return;
    end
    isBdf = raw(1) == 255 && strcmp(char(raw(2:8)), 'BIOSEMI');
    isEdf = strcmp(strtrim(char(raw(1:8))), '0');
    if ~isBdf && ~isEdf
        summ = "NOT a readable EDF/BDF header"; note = "likely ENCRYPTED (TDBRAIN needs decryption key/script)";
        logline(fid, '    !! First 8 bytes: %s   -> %s', mat2str(double(raw(1:8))), note);
        return;
    end
    hdr = char(raw);
    patient = strtrim(hdr(9:88)); recording = strtrim(hdr(89:168));
    startDate = strtrim(hdr(169:176)); startTime = strtrim(hdr(177:184));
    nRec = str2double(hdr(237:244)); durRec = str2double(hdr(245:252)); nSig = str2double(hdr(253:256));
    sigHdr = fread(f2, nSig * 256, 'uint8=>char')';
    labels = strings(1, nSig); nSamp = zeros(1, nSig); physDim = strings(1, nSig); prefilt = strings(1, nSig);
    for k = 1:nSig
        labels(k)  = strtrim(sigHdr((k-1)*16 + (1:16)));
        physDim(k) = strtrim(sigHdr(nSig*(16+80) + (k-1)*8 + (1:8)));
        prefilt(k) = strtrim(sigHdr(nSig*(16+80+8*5) + (k-1)*80 + (1:80)));
        nSamp(k)   = str2double(sigHdr(nSig*(16+80+8*5+80) + (k-1)*8 + (1:8)));
    end
    fs = nSamp / durRec;
    fmt = ternary(isBdf, 'BDF (24-bit)', 'EDF');
    logline(fid, '    %s: %d signals, %d records x %g s = %.1f s, patient="%s", rec="%s", start=%s %s', ...
        fmt, nSig, nRec, durRec, nRec * durRec, patient, recording, startDate, startTime);
    logline(fid, '    Labels : %s', strjoin(labels, ', '));
    logline(fid, '    Fs     : %s', mat2str(unique(fs)));
    logline(fid, '    Units  : %s', strjoin(unique(physDim), ', '));
    logline(fid, '    Prefilt: %s', strjoin(unique(prefilt), ' | '));
    summ = string(sprintf('%s %d ch, %g Hz, %.1f s', fmt, nSig, fs(1), nRec * durRec));
end

function [summ, note] = inspectH5(fid, fp)
    note = "";
    try
        info = h5info(fp);
        ds = collectH5(info, '');
        logline(fid, '    HDF5 datasets (%d):', numel(ds));
        for k = 1:min(numel(ds), 40)
            logline(fid, '      %s', ds{k});
        end
        summ = sprintf('HDF5 with %d datasets', numel(ds));
    catch ME
        summ = "HDF5 (read failed)"; note = string(ME.message);
    end
    summ = string(summ);
end

function out = collectH5(g, prefix)
    out = {};
    for k = 1:numel(g.Datasets)
        out{end + 1} = sprintf('%s/%s  %s %s', prefix, g.Datasets(k).Name, g.Datasets(k).Datatype.Class, mat2str(g.Datasets(k).Dataspace.Size)); %#ok<AGROW>
    end
    for k = 1:numel(g.Groups)
        out = [out collectH5(g.Groups(k), g.Groups(k).Name)]; %#ok<AGROW>
    end
end
