@echo off
REM ============================================================================
REM GitHub Upload Helper Script
REM ============================================================================
REM This script helps you upload the RAG system to GitHub
REM 
REM IMPORTANT: Edit this file and replace:
REM   YOUR_USERNAME with your GitHub username
REM   YOUR_REPO_NAME with your repository name
REM ============================================================================

echo.
echo ========================================================================
echo  Production RAG System - GitHub Upload Helper
echo ========================================================================
echo.

REM Change to project directory (update if needed)
cd /d "%~dp0"

echo [1/8] Checking Git installation...
git --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Git is not installed!
    echo Please download from: https://git-scm.com/downloads
    pause
    exit /b 1
)
echo ✓ Git is installed
echo.

echo [2/8] Initializing Git repository (if needed)...
if not exist .git (
    git init
    echo ✓ Git repository initialized
) else (
    echo ✓ Git repository already exists
)
echo.

echo [3/8] Configuring Git user (update in script if needed)...
git config --global user.name "Mayank Tatwade"
REM IMPORTANT: Update your email address below!
git config --global user.email "your.email@example.com"
echo ✓ Git user configured
echo.

echo [4/8] Checking for sensitive files...
if exist .env (
    findstr /C:".env" .gitignore >nul 2>&1
    if errorlevel 1 (
        echo WARNING: .env exists but may not be in .gitignore!
        echo Please verify .gitignore before continuing.
        pause
    ) else (
        echo ✓ .env is properly ignored
    )
) else (
    echo ✓ No .env file found (good)
)
echo.

echo [5/8] Adding files to Git...
git add .
echo ✓ Files staged for commit
echo.

echo Files to be committed:
git status --short
echo.

echo [6/8] Creating initial commit...
git commit -m "Initial commit: Production RAG system with hybrid retrieval, reranking, and benchmarking"
echo ✓ Commit created
echo.

echo ========================================================================
echo  MANUAL STEP REQUIRED: Create GitHub Repository
echo ========================================================================
echo.
echo 1. Go to: https://github.com/new
echo 2. Repository name: production-rag-system (or your choice)
echo 3. Description: Production-grade RAG system with hybrid retrieval
echo 4. Public or Private (your choice)
echo 5. DO NOT check "Initialize with README"
echo 6. Click "Create repository"
echo.
echo After creating the repository, note your repository URL
echo Example: https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
echo.
pause
echo.

echo [7/8] Adding remote repository...
echo.
echo IMPORTANT: Update the command below with YOUR repository URL!
echo.
echo Example command:
echo   git remote add origin https://github.com/mayanktatwade/production-rag-system.git
echo.
set /p REPO_URL="Enter your GitHub repository URL: "

git remote remove origin 2>nul
git remote add origin %REPO_URL%

git remote -v
echo ✓ Remote repository added
echo.

echo [8/8] Pushing to GitHub...
echo.
echo You will be prompted for credentials:
echo   Username: Your GitHub username
echo   Password: Your Personal Access Token (NOT your GitHub password)
echo.
echo If you don't have a token, get one from:
echo   https://github.com/settings/tokens
echo   Scopes needed: "repo" (full control)
echo.
pause
echo.

git branch -M main
git push -u origin main

if errorlevel 1 (
    echo.
    echo ERROR: Push failed!
    echo.
    echo Common issues:
    echo   1. Wrong credentials - Use Personal Access Token as password
    echo   2. Repository URL incorrect - Check git remote -v
    echo   3. Network issues - Check your internet connection
    echo.
    echo Get Personal Access Token from:
    echo   https://github.com/settings/tokens
    echo.
    pause
    exit /b 1
)

echo.
echo ========================================================================
echo  SUCCESS! Your project is now on GitHub!
echo ========================================================================
echo.
echo Next steps:
echo   1. Visit your repository to verify upload
echo   2. Add topics/tags: machine-learning, rag, nlp, llm, python
echo   3. Update README with actual repository URL
echo   4. Share your repository!
echo.
echo Repository URL (copy and visit):
git remote get-url origin
echo.
pause
