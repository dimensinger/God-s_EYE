$ErrorActionPreference = "Stop"

$sources = @(
  "cfop_api_main.cpp",
  "Cube.cpp",
  "Cross.cpp",
  "F2l.cpp",
  "Oll.cpp",
  "Pll.cpp",
  "CubeSolver.cpp",
  "miscellaneous.cpp",
  "Optimiser.cpp"
)

$output = "cfop_api_solver.exe"

if (Test-Path "C:\msys64\ucrt64\bin") {
  $env:Path = "C:\msys64\ucrt64\bin;C:\msys64\usr\bin;$env:Path"
}

function Has-Command($name) {
  return $null -ne (Get-Command $name -ErrorAction SilentlyContinue)
}

if (Has-Command "g++") {
  & g++ -std=c++17 -O2 -o $output @sources
} elseif (Test-Path "C:\msys64\ucrt64\bin\g++.exe") {
  & "C:\msys64\ucrt64\bin\g++.exe" -std=c++17 -O2 -o $output @sources
} elseif (Has-Command "clang++") {
  & clang++ -std=c++17 -O2 -o $output @sources
} elseif (Has-Command "cl") {
  & cl /std:c++17 /O2 /EHsc /Fe:$output @sources
} else {
  throw "No C++17 compiler found. Install MinGW g++, LLVM clang++, or run from a Visual Studio Developer PowerShell."
}

if (!(Test-Path $output)) {
  throw "Build finished without producing $output"
}

Write-Output "Built $output"
