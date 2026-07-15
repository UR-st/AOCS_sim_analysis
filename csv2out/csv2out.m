% 1. CSVファイルの読み込み
data = readmatrix('test_quaternion_cal.csv');

% 2. FileTypeを'text'に指定して書き出し（修正版）
writematrix(data, 'output.out', 'FileType', 'text', 'Delimiter', 'space');