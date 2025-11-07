@echo off
echo ================================================================================
echo   SISTEMA DE PRECIFICACAO DE SEGURO DE CARRO
echo   Iniciando servidor web...
echo ================================================================================
echo.

cd web_app
echo Acessando pasta web_app...
echo.

echo Iniciando Flask em http://localhost:5000
echo.
echo  Paginas disponiveis:
echo  - Simulador: http://localhost:5000
echo  - Estatisticas: http://localhost:5000/estatisticas
echo.
echo  Pressione CTRL+C para parar o servidor
echo.
echo ================================================================================
echo.

..\..\.web_app\python.exe app.py

pause
