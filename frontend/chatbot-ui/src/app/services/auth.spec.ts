import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';

import { Subject, of } from 'rxjs';

import { Auth } from './auth';
import { Session } from './session';

describe('Auth', () => {
  let service: Auth;
  let http: HttpTestingController;
  let sessionId$: Subject<string> | null;
  let sessionId: string;
  let stored: Record<string, string>;

  beforeEach(() => {
    sessionId = 'guest-session';
    sessionId$ = null;
    stored = {};
    // localStorage isn't available in every test environment, so stub it.
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => stored[k] ?? null,
      setItem: (k: string, v: string) => (stored[k] = v),
      removeItem: (k: string) => delete stored[k],
    });
    TestBed.configureTestingModule({
      providers: [
        provideHttpClient(),
        provideHttpClientTesting(),
        { provide: Session, useValue: { getOrCreateSessionId: () => sessionId$ ?? of(sessionId) } },
      ],
    });
    service = TestBed.inject(Auth);
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    http.verify();
    vi.unstubAllGlobals();
  });

  it('login sends the guest session_id so the cart can follow the user', () => {
    service.login('a@b.com', 'pw').subscribe();

    const req = http.expectOne('/api/auth/login');
    expect(req.request.body).toEqual({ email: 'a@b.com', password: 'pw', session_id: 'guest-session' });
    req.flush({ access_token: 't', token_type: 'bearer', user_id: 1 });
  });

  it('signup sends the guest session_id', () => {
    service.signup('a@b.com', 'pw', 'Ann').subscribe();

    const req = http.expectOne('/api/auth/signup');
    expect(req.request.body).toEqual({ email: 'a@b.com', password: 'pw', name: 'Ann', session_id: 'guest-session' });
    req.flush({ access_token: 't', token_type: 'bearer', user_id: 1 });
  });

  it('waits for the session to be created before sending', () => {
    sessionId$ = new Subject<string>();
    service.login('a@b.com', 'pw').subscribe();

    http.expectNone('/api/auth/login'); // the session isn't ready yet
    sessionId$.next('fresh-session');

    const req = http.expectOne('/api/auth/login');
    expect(req.request.body.session_id).toBe('fresh-session');
    req.flush({ access_token: 't', token_type: 'bearer', user_id: 1 });
  });

  it('stores the token on success', () => {
    service.login('a@b.com', 'pw').subscribe();
    http.expectOne('/api/auth/login').flush({ access_token: 'tok', token_type: 'bearer', user_id: 1 });

    expect(service.getToken()).toBe('tok');
  });
});
