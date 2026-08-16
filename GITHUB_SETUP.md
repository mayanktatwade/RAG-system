# GitHub Setup Guide

This guide walks you through uploading this project to GitHub.

## Prerequisites

1. **Git installed**: Check with `git --version`
   - If not installed, download from: https://git-scm.com/downloads

2. **GitHub account**: Create one at https://github.com if needed

## Step-by-Step Instructions

### 1. Initialize Git Repository (if not already done)

```bash
# Navigate to project directory
cd "c:\Users\Mayank\Desktop\RAG system"

# Initialize git (skip if already initialized)
git init
```

### 2. Configure Git (First Time Only)

```bash
# Set your name and email
git config --global user.name "Mayank Tatwade"
git config --global user.email "your.email@example.com"
```

### 3. Create Repository on GitHub

1. Go to https://github.com
2. Click the **+** icon (top right) → **New repository**
3. Fill in:
   - **Repository name**: `production-rag-system` (or your preferred name)
   - **Description**: "Production-grade RAG system with hybrid retrieval and benchmarking"
   - **Visibility**: Public or Private (your choice)
   - **DO NOT** check "Initialize with README" (we already have one)
4. Click **Create repository**

### 4. Add All Files to Git

```bash
# Add all files (respects .gitignore)
git add .

# Check what will be committed
git status
```

### 5. Create Initial Commit

```bash
# Commit with message
git commit -m "Initial commit: Production RAG system with hybrid retrieval, reranking, and benchmarking"
```

### 6. Connect to GitHub Repository

Replace `YOUR_USERNAME` with your GitHub username and `REPO_NAME` with your repository name:

```bash
# Add remote origin
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git

# Verify remote was added
git remote -v
```

Example:
```bash
git remote add origin https://github.com/mayanktatwade/production-rag-system.git
```

### 7. Push to GitHub

```bash
# Push to main branch
git branch -M main
git push -u origin main
```

**Note**: If prompted for credentials:
- **Username**: Your GitHub username
- **Password**: Use a **Personal Access Token** (not your GitHub password)

### 8. Create Personal Access Token (if needed)

If you don't have a token:

1. Go to GitHub → **Settings** → **Developer settings** → **Personal access tokens** → **Tokens (classic)**
2. Click **Generate new token** → **Generate new token (classic)**
3. Give it a name: "RAG System Upload"
4. Select scopes: Check **repo** (full control of private repositories)
5. Click **Generate token**
6. **Copy the token immediately** (you won't see it again!)
7. Use this token as your password when pushing

### 9. Verify Upload

1. Go to your GitHub repository URL
2. You should see all files including README.md displayed
3. Check that `.env` is **not** uploaded (should be in .gitignore)

## Complete Command Sequence (Copy-Paste)

```bash
# Navigate to project
cd "c:\Users\Mayank\Desktop\RAG system"

# Initialize git (if needed)
git init

# Configure git (first time only - update email!)
git config --global user.name "Mayank Tatwade"
git config --global user.email "your.email@example.com"

# Add all files
git add .

# Commit
git commit -m "Initial commit: Production RAG system with hybrid retrieval, reranking, and benchmarking"

# Add remote (replace with your actual repo URL)
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git

# Push to GitHub
git branch -M main
git push -u origin main
```

## Future Updates

After the initial push, to upload changes:

```bash
# Check what changed
git status

# Add specific files
git add README.md
git add src/pipeline.py

# Or add all changed files
git add .

# Commit with descriptive message
git commit -m "Add query rewriting feature"

# Push to GitHub
git push
```

## Create a New Branch (for features)

```bash
# Create and switch to new branch
git checkout -b feature-name

# Make your changes, then commit
git add .
git commit -m "Add new feature"

# Push branch to GitHub
git push -u origin feature-name
```

## Troubleshooting

### Error: "remote origin already exists"

```bash
# Remove existing remote
git remote remove origin

# Add correct remote
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git
```

### Error: "failed to push some refs"

```bash
# Pull first (if remote has changes)
git pull origin main --rebase

# Then push
git push -u origin main
```

### Error: "support for password authentication was removed"

You need to use a Personal Access Token instead of your password. See step 8 above.

### Large Files Warning

If Git warns about large files:

1. Check `.gitignore` includes:
   ```
   data/
   .venv/
   __pycache__/
   *.pyc
   ```

2. Remove accidentally added files:
   ```bash
   git rm --cached -r data/
   git commit -m "Remove data directory"
   git push
   ```

## SSH Authentication (Alternative to HTTPS)

For easier future pushes without entering tokens:

### 1. Generate SSH Key

```bash
# Generate key (press Enter for defaults)
ssh-keygen -t ed25519 -C "your.email@example.com"

# Start SSH agent
eval "$(ssh-agent -s)"

# Add key
ssh-add ~/.ssh/id_ed25519
```

### 2. Add to GitHub

```bash
# Copy public key (Windows)
type %USERPROFILE%\.ssh\id_ed25519.pub

# Copy public key (Linux/Mac)
cat ~/.ssh/id_ed25519.pub
```

1. Go to GitHub → **Settings** → **SSH and GPG keys**
2. Click **New SSH key**
3. Paste your public key
4. Click **Add SSH key**

### 3. Change Remote to SSH

```bash
# Change remote URL
git remote set-url origin git@github.com:YOUR_USERNAME/REPO_NAME.git

# Verify
git remote -v
```

Now `git push` won't require authentication!

## Recommended .gitignore Additions

Already included in the project, but verify these are in `.gitignore`:

```
# Environment
.env
*.env.*
!.env.example

# Data
data/
docs/raw/*
!docs/raw/.gitkeep

# Python
__pycache__/
*.pyc
.venv/

# IDE
.vscode/
.idea/

# OS
.DS_Store
Thumbs.db
```

## Next Steps After Upload

1. **Add repository description** on GitHub
2. **Add topics/tags**: machine-learning, rag, nlp, retrieval, llm, python
3. **Create releases**: Tag versions (v1.0.0, v1.1.0, etc.)
4. **Enable GitHub Pages** (optional): For documentation
5. **Add badges** to README (build status, license, etc.)

## Sample README Badges

Add these at the top of your README.md:

```markdown
![Python Version](https://img.shields.io/badge/python-3.11+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Code Style](https://img.shields.io/badge/code%20style-black-000000.svg)
```

---

**Questions?** Check GitHub's official guide: https://docs.github.com/en/get-started/importing-your-projects-to-github
