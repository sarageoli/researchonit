"""FastAPI application: the web UI and the REST API.

    kb serve                                   # http://127.0.0.1:8000
    uvicorn kb.api.app:create_app --factory    # same, by hand

Interactive API docs are at /docs. Errors are answered as
``{"error": "..."}`` with the HTTP status, as the UI expects.
"""

from __future__ import annotations

import logging
import secrets
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from kb.config import get_settings

TOKEN_COOKIE = 'kb_token'


def _authorized(request: Request, token: str) -> bool:
    header = request.headers.get('authorization', '')
    supplied = (header[7:] if header.lower().startswith('bearer ') else '') or \
        request.cookies.get(TOKEN_COOKIE, '') or request.query_params.get('token', '')
    return bool(supplied) and secrets.compare_digest(supplied, token)


def create_app() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    settings = get_settings()

    # Imported here: building the services loads the RAG stack (models, Chroma).
    from kb.api import services
    from kb.api.routers import chat, ingest, inventory, jobs, library, papers, sync, system
    from kb.api.routers import settings as settings_router
    from scripts.vectorstore import DEFAULT_CHROMA_DIR, reset_client
    from scripts import model_catalog

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        services.scheduler.start()  # resumes jobs left unfinished by a previous run
        # Find local models now, so the first chat or model menu does not wait for it.
        threading.Thread(target=model_catalog.discover, name='model-discovery', daemon=True).start()
        services.logger.info('ResearchOnIt ready on http://%s:%s', settings.web_ui_host, settings.web_ui_port)
        yield
        services.scheduler.stop()
        reset_client(DEFAULT_CHROMA_DIR)

    app = FastAPI(title='ResearchOnIt', version='0.2.0', lifespan=lifespan,
                  description='RAG over your papers: retrieval, cited answers, reader, notes, inventory, ingestion.')

    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=['*'],
                           allow_headers=['*'], allow_credentials=True)

    if settings.web_ui_token:
        @app.middleware('http')
        async def require_token(request: Request, call_next):
            if request.url.path.startswith('/static/'):
                return await call_next(request)
            if not _authorized(request, settings.web_ui_token):
                return JSONResponse({'error': 'Unauthorized: send the WEB_UI_TOKEN as a Bearer token, '
                                     'or open /?token=<token> once in the browser.'}, status_code=401)
            if request.query_params.get('token') and request.url.path == '/':
                # Opened as /?token=...: keep it in a cookie and drop it from the address bar.
                response = RedirectResponse('/', status_code=303)
            else:
                response = await call_next(request)
            if request.cookies.get(TOKEN_COOKIE) != settings.web_ui_token:
                response.set_cookie(TOKEN_COOKIE, settings.web_ui_token, httponly=True, samesite='strict')
            return response

    @app.middleware('http')
    async def revalidate_ui(request: Request, call_next):
        # Without Cache-Control, browsers reuse /static files heuristically for
        # hours after an update (an old router.js without the newest pages).
        # no-cache = revalidate every time; unchanged files answer 304 (ETag).
        response = await call_next(request)
        if request.url.path == '/' or request.url.path.startswith('/static/'):
            response.headers.setdefault('Cache-Control', 'no-cache')
        return response

    @app.exception_handler(services.ApiError)
    async def api_error(_request: Request, exc: services.ApiError):
        return JSONResponse({'error': exc.message, **exc.extra}, status_code=exc.status)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_request: Request, exc: StarletteHTTPException):
        message = 'Endpoint not found' if exc.status_code == 404 and exc.detail == 'Not Found' else exc.detail
        return JSONResponse({'error': message}, status_code=exc.status_code, headers=getattr(exc, 'headers', None))

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError):
        problems = '; '.join(f"{'.'.join(str(p) for p in e['loc'] if p != 'body')}: {e['msg']}" for e in exc.errors())
        return JSONResponse({'error': f'Invalid request: {problems}'}, status_code=400)

    for module in (system, settings_router, sync, library, papers, chat, ingest, jobs, inventory):
        app.include_router(module.router)
    app.mount('/static', StaticFiles(directory=services.STATIC_DIR), name='static')
    return app
