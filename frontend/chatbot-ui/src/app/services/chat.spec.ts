import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';

import { Auth } from './auth';
import { Chat } from './chat';

describe('Chat', () => {
  let service: Chat;
  let http: HttpTestingController;
  let authHeader: Record<string, string>;

  beforeEach(() => {
    authHeader = {};
    TestBed.configureTestingModule({
      providers: [
        provideHttpClient(),
        provideHttpClientTesting(),
        // A stub, so these tests don't depend on localStorage.
        { provide: Auth, useValue: { authHeader: () => authHeader } },
      ],
    });
    service = TestBed.inject(Chat);
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => http.verify());

  it('should be created', () => {
    expect(service).toBeTruthy();
  });

  it('send posts the message and session to /api/chat and maps the reply', () => {
    let reply: string | undefined;
    service.send('hello', 'test-session-id').subscribe((r) => (reply = r.reply));

    const req = http.expectOne('/api/chat');
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({ session_id: 'test-session-id', message: 'hello' });
    req.flush({ response: 'Hi there' });

    expect(reply).toBe('Hi there');
  });

  it('send has no Authorization header for a guest', () => {
    service.send('hello', 's1').subscribe();

    const req = http.expectOne('/api/chat');
    expect(req.request.headers.has('Authorization')).toBe(false);
    req.flush({ response: '' });
  });

  it('send includes the Authorization header when logged in', () => {
    authHeader = { Authorization: 'Bearer abc' };
    service.send('hello', 's1').subscribe();

    const req = http.expectOne('/api/chat');
    expect(req.request.headers.get('Authorization')).toBe('Bearer abc');
    req.flush({ response: '' });
  });

  it('getConversation fetches history for the session', () => {
    const history = { session_id: 's1', history: [{ role: 'user', content: 'hi' }], message_count: 1 };
    let result: unknown;
    service.getConversation('s1').subscribe((r) => (result = r));

    const req = http.expectOne('/api/conversation/s1');
    expect(req.request.method).toBe('GET');
    req.flush(history);

    expect(result).toEqual(history);
  });

  it('sendFeedback posts the trace id, value and comment', () => {
    service.sendFeedback('trace-1', true, 'nice').subscribe();

    const req = http.expectOne('/api/feedback');
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({ trace_id: 'trace-1', value: true, comment: 'nice' });
    req.flush({});
  });
});
