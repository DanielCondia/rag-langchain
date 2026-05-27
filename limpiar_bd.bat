@echo off
chcp 65001 >nul
title Limpieza ChromaDB — RAG Hospital San Rafael

echo.
echo ============================================
echo   LIMPIEZA COMPLETA DE BASE DE DATOS ChromaDB
echo   RAG Hospital San Rafael
echo ============================================
echo.
echo  Esto elimina:
echo    - Todos los vectores indexados de los PDFs
echo    - El cache de respuestas (qa_cache)
echo.
echo  NO elimina los PDFs en data_local\
echo.
echo  IMPORTANTE: El servidor FastAPI debe estar
echo  apagado antes de continuar.
echo.

:: Verificar si el puerto 8000 esta en uso
netstat -ano | find ":8000 " | find "LISTENING" >nul 2>&1
if %errorlevel% == 0 (
    echo  [!] ATENCION: Se detecto el servidor corriendo
    echo      en el puerto 8000. Apagalo primero y
    echo      vuelve a ejecutar este script.
    echo.
    pause
    exit /b 1
)

echo  [OK] Puerto 8000 libre. Servidor apagado.
echo.
set /p confirm= Escribir "SI" para confirmar la limpieza:

if /i not "%confirm%"=="SI" (
    echo.
    echo  Operacion cancelada. No se elimino nada.
    echo.
    pause
    exit /b 0
)

echo.
echo  Eliminando src\chroma_db_pdf\ ...

if exist "src\chroma_db_pdf" (
    rmdir /s /q "src\chroma_db_pdf"
    if %errorlevel% == 0 (
        echo  [OK] ChromaDB eliminada correctamente.
    ) else (
        echo  [ERROR] No se pudo eliminar el directorio.
        echo          Verifica que el servidor este apagado.
        pause
        exit /b 1
    )
) else (
    echo  [INFO] El directorio ya estaba limpio.
)

echo.
echo ================================================
echo  Limpieza completada.
echo.
echo  Proximos pasos:
echo    1. Inicia el servidor:
echo       uvicorn main:app --host 0.0.0.0 --port 8000
echo    2. Sube los PDFs desde el frontend
echo    3. Espera que termine la indexacion
echo ================================================
echo.
pause
