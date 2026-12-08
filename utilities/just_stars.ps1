$pairStem = 'SET 1__2023_05_31__FAI_lv1_NIR_20230531_105719_105719_6.0.4__FAI_lv1_NIR_20230531_105720_105720_6.0.4_delta_g8_pair'
$allLabels = "dataset_2frame\set1_delta_g8_full\labels\test\$pairStem.txt"
$starLabels = "example\${pairStem}_stars.txt"

Get-Content $allLabels |
  Where-Object { $_ -match '^0\s' } |
  Set-Content $starLabels -Encoding ascii

.\.venv\Scripts\python.exe visualize_manual_labels.py `
  '..\DUST\SET 1\2023_05_31\Images\FAI_lv1_NIR_20230531_105719_105719_6.0.4.png'  --labels $starLabels --output "example\${pairStem}_stars.png"