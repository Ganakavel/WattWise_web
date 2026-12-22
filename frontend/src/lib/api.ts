const TOKEN_KEY = 'wattwise_jwt';

const ENV_API_URL = (
  (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_URL ||
  (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE_URL ||
  '/api'
).replace(/\/$/, '');

export function resolveApiUrl(path: string): string {
  if (path.startsWith('http://') || path.startsWith('https://')) {
    return path;
  }
  if (!ENV_API_URL || ENV_API_URL === '/api') {
    return path.startsWith('/api') ? path : `/api${path.startsWith('/') ? '' : '/'}${path}`;
  }
  if (ENV_API_URL.endsWith('/api') && path.startsWith('/api')) {
    return `${ENV_API_URL}${path.slice(4)}`;
  }
  return `${ENV_API_URL}${path.startsWith('/') ? '' : '/'}${path}`;
}

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string | null): void {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

export async function apiFetch<T = unknown>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const token = getToken();
  const headers = new Headers(options.headers || {});
  if (token) {
    headers.set('Authorization', `Bearer ${token}`);
  }
  if (
    options.body &&
    !(options.body instanceof FormData) &&
    !headers.has('Content-Type')
  ) {
    headers.set('Content-Type', 'application/json');
  }

  const targetUrl = resolveApiUrl(path);
  const res = await fetch(targetUrl, { ...options, headers });
  const isAuthEndpoint =
    path.startsWith('/api/auth/login') ||
    path.startsWith('/api/auth/register') ||
    path.startsWith('/api/auth/me');

  if (res.status === 401 && !isAuthEndpoint) {
    setToken(null);
    if (!window.location.pathname.startsWith('/login')) {
      window.location.href = '/login';
    }
    throw new Error('Session expired. Please log in again.');
  }

  if (!res.ok) {
    if (res.status === 401 && path.startsWith('/api/auth/me')) {
      setToken(null);
    }
    let detail = `Request failed (${res.status})`;
    try {
      const errData = await res.json();
      detail = errData.detail || errData.message || detail;
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function buildLiveWsUrl(): string {
  const token = getToken() || '';
  if (ENV_API_URL.startsWith('http://') || ENV_API_URL.startsWith('https://')) {
    const parsed = new URL(ENV_API_URL);
    const wsProto = parsed.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${wsProto}//${parsed.host}/ws/live?token=${encodeURIComponent(token)}`;
  }
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/ws/live?token=${encodeURIComponent(token)}`;
}
