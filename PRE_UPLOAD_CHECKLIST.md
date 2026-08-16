# Pre-Upload Checklist

Complete this checklist before uploading to GitHub to ensure a clean, professional repository.

## Security & Privacy

- [ ] **Verify .env is NOT tracked**
  ```bash
  git status
  # Should NOT show .env in the list
  ```

- [ ] **Check for API keys in code**
  ```bash
  # Search for potential secrets
  grep -r "sk-" src/ scripts/ app/ benchmark/ 2>nul
  grep -r "gsk_" src/ scripts/ app/ benchmark/ 2>nul
  grep -r "ANTHROPIC_API_KEY.*=" src/ scripts/ app/ benchmark/ 2>nul
  ```
  Result should be empty or only show `.env.example` references

- [ ] **Verify .env.example has placeholder values**
  - Open `.env.example`
  - Confirm all keys show placeholder values (not real keys)

- [ ] **Check for personal information**
  - No personal email addresses in code (except author attribution)
  - No internal company names or proprietary info
  - No personal file paths (e.g., `C:\Users\YourName\...`)

## File Cleanup

- [ ] **Remove unnecessary files**
  ```bash
  # Check for these and delete if present:
  # - resume_sample.tex (personal file?)
  # - TODO.md, NOTES.md (personal notes)
  # - *.draft.* (draft files)
  ```

- [ ] **Verify .gitignore is working**
  ```bash
  git status
  # Should NOT show:
  # - .venv/
  # - __pycache__/
  # - data/chroma/
  # - *.pyc
  # - .pytest_cache/
  ```

- [ ] **Check file sizes**
  ```bash
  # Find large files (> 50MB)
  # Large files should be in .gitignore
  ```

## Documentation

- [x] **README.md is complete**
  - Installation instructions
  - Quick start guide
  - Configuration reference
  - Examples
  - Author attribution

- [x] **LICENSE file exists**
  - MIT License with your name

- [x] **Code of Conduct** (optional but recommended)
  - Can use GitHub's default when creating repo

- [ ] **Update repository URL in README**
  - Search for `<repository-url>` and replace with actual URL
  - Search for `yourusername` and replace with actual username

## Code Quality

- [ ] **No hardcoded paths**
  ```bash
  # Search for absolute paths
  grep -r "C:\\\\Users" src/ scripts/ app/ 2>nul
  grep -r "/Users/Mayank" src/ scripts/ app/ 2>nul
  ```

- [ ] **No TODO/FIXME in production code** (optional)
  ```bash
  grep -rn "TODO\|FIXME" src/ scripts/ app/
  # Review and resolve or document
  ```

- [ ] **All imports work**
  ```bash
  # Test imports
  python -c "from src.pipeline import RAGPipeline; print('OK')"
  ```

## Testing

- [ ] **Tests pass**
  ```bash
  pytest tests/ -v
  # All tests should pass or be skipped (not fail)
  ```

- [ ] **Requirements.txt is up to date**
  ```bash
  pip freeze > requirements_check.txt
  # Compare with requirements.txt, update if needed
  del requirements_check.txt
  ```

## Final Verification

- [ ] **Git status is clean**
  ```bash
  git status
  # No unexpected files in staging area
  ```

- [ ] **Commit message is descriptive**
  ```bash
  # Good: "Initial commit: Production RAG system with hybrid retrieval, reranking, and benchmarking"
  # Bad: "first commit" or "initial"
  ```

- [ ] **All important files are tracked**
  ```bash
  git ls-files
  # Should include:
  # - README.md
  # - LICENSE
  # - requirements.txt
  # - .gitignore
  # - .env.example
  # - All src/ files
  # - All scripts/ files
  # - All app/ files
  ```

## Post-Upload Tasks

After successfully pushing to GitHub:

- [ ] **Verify upload on GitHub website**
  - Navigate to repository URL
  - Check README renders correctly
  - Verify .env is NOT visible

- [ ] **Add repository description**
  - Go to repository Settings
  - Add: "Production-grade RAG system with hybrid retrieval and benchmarking"

- [ ] **Add topics/tags**
  - Click "Add topics" on repository page
  - Add: `machine-learning`, `rag`, `nlp`, `llm`, `python`, `chromadb`, `retrieval`, `benchmarking`

- [ ] **Update README with actual repository URL**
  ```bash
  # Clone URL and installation commands should use real repo URL
  ```

- [ ] **Enable GitHub Issues** (optional)
  - Settings → Features → Check "Issues"

- [ ] **Create first release** (optional)
  ```bash
  git tag -a v1.0.0 -m "Production RAG system v1.0.0"
  git push origin v1.0.0
  ```

- [ ] **Star your own repository** (optional)
  - Shows confidence in your work!

## Common Mistakes to Avoid

❌ **Don't push:**
- API keys or secrets
- Virtual environment (`.venv/`)
- Cache files (`__pycache__/`, `.pytest_cache/`)
- Data files (`data/chroma/`)
- Personal documents in `docs/raw/`
- IDE settings (`.vscode/`, `.idea/`)

✅ **Do push:**
- Source code (`src/`, `scripts/`, `app/`)
- Tests (`tests/`)
- Documentation (README, LICENSE)
- Configuration templates (`.env.example`)
- Requirements (`requirements.txt`)
- GitHub workflows (`.github/workflows/`)

## Quick Security Scan

Run this before pushing:

```bash
# Check for common secret patterns
grep -rE "(password|secret|token|key).*=.*['\"][^'\"]{20,}" src/ scripts/ app/

# Check for email addresses (should only be in author attribution)
grep -rE "[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}" src/ scripts/ app/

# Check for IP addresses
grep -rE "\b([0-9]{1,3}\.){3}[0-9]{1,3}\b" src/ scripts/ app/
```

If any matches found, review carefully!

## Emergency: Already Pushed Secrets?

If you accidentally pushed API keys or secrets:

1. **Immediately rotate/revoke the exposed keys**
   - Anthropic: https://console.anthropic.com/settings/keys
   - OpenAI: https://platform.openai.com/api-keys
   - Groq: https://console.groq.com/keys

2. **Remove from Git history**
   ```bash
   # Remove file from all commits
   git filter-branch --force --index-filter \
     "git rm --cached --ignore-unmatch .env" \
     --prune-empty --tag-name-filter cat -- --all
   
   # Force push
   git push origin --force --all
   ```

3. **Add to .gitignore immediately**
   ```bash
   echo ".env" >> .gitignore
   git add .gitignore
   git commit -m "Add .env to gitignore"
   git push
   ```

---

**Ready to upload?** If all checkboxes are complete, proceed with `git_commands.txt`!
