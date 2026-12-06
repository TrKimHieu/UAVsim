# Theo dõi dung lượng assets\raw theo từng asset, làm mới mỗi 2 giây. Ctrl-C để thoát.
$root = Join-Path (Split-Path $PSScriptRoot) 'assets\raw'
while ($true) {
    Clear-Host
    "assets\raw  $(Get-Date -Format HH:mm:ss)`n"
    $tot = 0
    foreach ($src in Get-ChildItem $root -Directory) {
        "[$($src.Name)]"
        foreach ($a in Get-ChildItem $src.FullName -Directory) {
            $f = Get-ChildItem $a.FullName -Recurse -File
            $mb = ($f | Measure-Object Length -Sum).Sum / 1MB
            $tot += $mb
            '  {0,-24} {1,4} file {2,9:N1} MB' -f $a.Name, $f.Count, $mb
        }
    }
    "`ntổng {0:N1} MB" -f $tot
    Start-Sleep 2
}
