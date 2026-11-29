# 작업 흐름 (사람용 안내)

## 역할

| 누가 | 하는 일 |
|---|---|
| Codex (Mac, Claude Code의 Codex 플러그인) | 작업 지시서(`docs/tasks/T-XX-*.md`) 하나를 브랜치 하나에서 구현 (코드 + 테스트) |
| GitHub Actions `ci` | 모든 PR에 ruff, shellcheck, pytest 자동 실행 |
| GitHub Actions `claude-review` | CI가 통과한 `codex/*` PR을 Claude가 자동 검토하고 결과를 댓글로 남김. 설정에 따라 자동으로 합침 |
| Claude (대화) | 작업 지시서 작성, `/codex:rescue`로 Codex에게 작업 전달, 브랜치 push와 PR 생성, 설계 변경, 사람이 요청한 검토 |
| 나 (kookim-koo) | 작업 순서 결정, Ubuntu와 클라우드 실행, 검토 결과를 Codex에 전달 |

## 작업 하나의 흐름

> GitHub의 `@codex` 연동과 Codex 클라우드는 OpenAI 쪽 버그로 지금 쓸 수 없음. 대신 Mac의
> Claude Code에 설치한 Codex 플러그인(`openai/codex-plugin-cc`)으로 Codex를 로컬에서 실행함.

1. **Claude에게 묶음 시작을 요청** (Mac의 Claude Code 대화에서, 예: "묶음 2 진행해").
   Claude는 작업 지시서마다 다음을 함:
   - `git worktree`로 `codex/T-XX-...` 브랜치를 따로 만들어 작업 지시서끼리 섞이지 않게 함.
   - `/codex:rescue`(내부적으로 `codex-companion.mjs task --write`)로 Codex에게 아래 지시를 전달:
     ```
     Read AGENTS.md and docs/tasks/T-02-task-spec.md.
     Implement that work order exactly, including every required test.
     You are already on branch codex/T-02-task-spec; do not switch branches.
     Before finishing, run: ruff check . && ruff format --check . && pytest -m "not slow"
     and make it pass. Do not commit or push.
     At the end, list anything you could not do or were unsure about (TODO(T-02)).
     ```
   - Codex가 끝나면 Claude가 결과를 확인하고 `T-XX: ...` 메시지로 커밋, push,
     `.github/pull_request_template.md`를 채운 `T-XX: ...` 제목의 PR 생성.
   - 직접 Codex를 부르고 싶으면 Claude Code에서
     `/codex:rescue --background <지시>` → `/codex:status`, `/codex:result`로 확인.
2. **CI 자동 실행.** 빨간색이면 Claude에게 "CI 실패, 고쳐줘" → Claude가 실패 로그를 붙여 `/codex:rescue --resume`으로 같은 Codex 스레드에 전달하고 다시 push.
3. **CI가 초록색이 되면 Claude가 자동 검토**하고 PR에 `VERDICT:` 댓글을 남김.
   - `APPROVE`: `AUTO_MERGE`가 켜져 있으면 자동으로 `main`에 합쳐짐. 꺼져 있으면 직접 Merge.
   - `REQUEST CHANGES`: Claude에게 "PR #N 반려 내용 반영해줘" → Claude가 번호 목록을 `/codex:rescue --resume`으로 Codex에 전달하고 push. push하면 CI와 검토가 다시 자동으로 돌아감. (PR 댓글의 `@codex` 태그는 쓰지 않음.)
   - `NEEDS HUMAN`: 세 번 넘게 반려됐거나 판단이 필요한 상황. 대화에서 Claude와 상의.
4. **Ubuntu 확인이 필요한 작업**(T-01, T-07 등)은 자동으로 합쳐지지 않음. 댓글에 적힌 명령을 Ubuntu에서 실행하고, 결과를 대화의 Claude에게 붙여줌.

## 최초 설정 (한 번만)

1. **Codex 플러그인 (Mac):** Node.js 18 이상(`brew install node`)과 Codex CLI
   (`brew install --cask codex` → `codex login`) 설치. Claude Code에서
   `/plugin marketplace add openai/codex-plugin-cc` → `/plugin install codex@openai-codex`
   → `/reload-plugins` → `/codex:setup`. 로컬 테스트용 Python 3.11 가상환경:
   ```bash
   python3.11 -m venv .venv && source .venv/bin/activate
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements/ci.txt
   ```
2. **자동 검토용 토큰:** Mac에 Claude Code 설치 (`npm install -g @anthropic-ai/claude-code`, Node.js 18 이상) → 터미널에서 `claude setup-token` → 출력된 토큰을 GitHub 저장소 **Settings → Secrets and variables → Actions → New repository secret**에 이름 `CLAUDE_CODE_OAUTH_TOKEN`으로 저장. 토큰은 한 번만 보이고, 1년 뒤 다시 만들어야 함.
3. **Claude GitHub 앱:** GitHub **Settings → Applications → Installed GitHub Apps → Claude**에서 이 저장소에 접근 권한이 있는지 확인.
4. **자동 합치기 (선택):** 저장소 **Settings → Secrets and variables → Actions → Variables**에서 `AUTO_MERGE` = `true`. 처음 몇 번은 꺼두고 검토 품질을 본 다음 켜는 걸 추천.

## 나와 맞춘 규칙

- **묶음 시작 전 확인:** Claude는 묶음을 시작하기 전에 그 묶음의 작업 지시서를 한국어로
  요약해서 보여줌 (무엇을 만드나, 전체 목표에서 어느 부분인가, 내가 확인할 것). 내가
  "진행해"라고 해야 Codex에게 넘김.
- **PR 설명 맨 위에 `## 한국어 요약`:** 모든 PR 설명은 이 절로 시작함.
  - 무엇이 바뀌었나
  - 전체 목표에서 어느 부분인가
  - Merge 전에 내가 확인할 것 2~3개

## 비용과 토큰 아끼는 규칙

- 자동 검토는 내 Claude 구독 사용량을 씀. Sonnet 모델, 최대 25턴, diff만 읽기로 제한해 둠.
- PR은 작게 (약 400줄 이하). 작업 지시서 하나 = PR 하나.
- CI가 실패하면 검토 자체가 돌지 않음 (토큰 0).
- Codex 작업은 내 ChatGPT 구독 사용량을 씀. Claude는 Codex에 지시를 넘기고 결과 diff만 확인.
- 규칙은 `AGENTS.md`에 한 번만 적고, 매번 설명하지 않기.
