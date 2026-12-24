# devPort Crawler

devport.kr 크롤링 서비스

## 기술 스택

- **Python 3.11+**
- **AWS Lambda + EventBridge** - 매일 스케줄 실행
- **OpenAI gpt-6-luna** - 한국어 번역, 분류, 콘텐츠 검증 (`LLM_MODEL`로 교체 가능)
- **trafilatura / readability / markdownify** - 본문 추출 (HTML → Markdown)
- **SQLAlchemy** - ORM
- **PostgreSQL** - 데이터베이스
- **Playwright** - JS 렌더링이 필요한 페이지에만 쓰는 폴백

## 주요 기능

### 데이터 소스

1. **개발 블로그**
   - Dev.to 인기 게시글 (최근 7일, 반응 `MIN_REACTIONS_DEVTO`개 이상) — 전체 본문 fetch

2. **개발자 커뮤니티**
   - Hacker News 인기 스토리 (원문 기사 본문 fetch)

3. **GitHub**
   - 주간 트렌딩 저장소 (별 50개 이상) — `git_repos`를 트렌딩 목록과 동기화
   - 추적 중인 프로젝트의 릴리스/태그와 일별 지표 (`port_sync`)

### 처리 파이프라인

```
목록 수집 → 이미 저장된 URL 제외 → 본문 수집(Markdown) → 중복 제거 → 콘텐츠 게이트
  → LLM 판정(본문 정상 여부·개발 관련성·카테고리·태그·제목) → 한국어 번역 → 출력 검증 → 기사별 즉시 저장
```

**본문 수집** (`app/crawlers/content.py`)
- 일반 HTTP 요청 + 본문 추출(trafilatura, readability, `<article>` 컨테이너 중 실제 문장이 가장 많이 남는 결과)
- 결과가 부실하면(SPA 껍데기, 봇 차단, 너무 짧음) 그 페이지만 Playwright로 렌더링
- GitHub 저장소 링크는 GitHub API로 README 원문을 가져옴, 영상/SNS/PDF 링크는 건너뜀
- 코드 블록·제목·목록·표 구조를 유지한 Markdown, 이미지·임베드·보이지 않는 문자 제거 (GitHub 트렌딩 README는 이미지 유지, 아래 참고)

**LLM** (`app/services/summarizer.py`)
- 기사 1개당 요청 1개 (배치 없음): ① JSON 판정 호출 → ② Markdown 번역 호출
- 판정 단계에서 오류/페이월/엉뚱한 본문, 개발과 무관한 글을 걸러 번역 비용을 쓰지 않음
- 번역은 요약이 아닌 충실한 번역 — 원문에 없는 내용 추가 금지, 코드 원문 유지, 합니다체 통일
- 출력 검증: 한국어 비율, 원문 대비 길이(부풀림 감지), 잘림(`finish_reason=length`) 시 재시도, 실패 시 저장 안 함
- GitHub 트렌딩은 README를 근거로 소개글 작성
  - README의 스크린샷·데모 GIF·다이어그램은 `![설명](URL)`로 소개글에 포함 — 상대 경로·`blob` 링크는 `raw.githubusercontent.com` 절대 URL로 바꿔 devport.kr에서도 그대로 표시됨
  - 배지·후원/커뮤니티 버튼·기여자 이미지·스타 차트는 제외, `<picture>`는 다크 모드 이미지 우선
  - 출력에서 README에 없는 이미지 URL은 제거 (지어낸 링크 방지)

## 빠른 시작

```bash
# 의존성 설치
pip install -r requirements.txt

# 환경 변수 설정
# .env 파일을 만들고 아래 "환경 변수" 항목을 채웁니다 (OPENAI_API_KEY 필수)

# 크롤러 실행 (소스 이름 하나를 인자로)
python -m app.handler devto
```

## 실행 소스

Lambda 이벤트 `{"source": "<소스>"}` 또는 `python -m app.handler <소스>`로 실행합니다.

| 소스 | 설명 |
| --- | --- |
| `devto` | Dev.to |
| `hackernews` | Hacker News |
| `all_blogs` | Dev.to + Hacker News |
| `github` | GitHub 트렌딩 |
| `port_sync` | 프로젝트 릴리스/지표 (`stages`, `project_ids` 선택) |
| `refresh_scores` | 기사 점수 재계산 (`days` 선택) |

작업이 실패하면(소스 접속 불가, LLM 크레딧 소진 등) `statusCode: 500`과 `error`를 반환하고 ERROR 로그를 남깁니다.

## 환경 변수

```env
DATABASE_URL=postgresql://user:pass@localhost:5432/devportdb
OPENAI_API_KEY=your-api-key
LLM_MODEL=gpt-6-luna            # 번역 품질을 더 높이려면 gpt-6.1-sol
LLM_TRIAGE_MODEL=gpt-6-luna
GITHUB_TOKEN=your-github-token  # README 수집 (API 한도 60 → 5000 req/h)
MIN_REACTIONS_DEVTO=4
```

## 라이센스

MIT
