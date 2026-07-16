@echo off
echo Running Neural Network Tests...
echo ==============================
.\build\Debug\NNByhand.exe > test_output.txt 2>&1
echo Tests completed! Output saved to test_output.txt
type test_output.txt
