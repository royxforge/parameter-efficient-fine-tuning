import { wsUrl } from '@/lib/api';
import type { TrainingProgress, WebSocketMessage } from '@/types';

export interface TrainingSocketHandlers {
  token?: string | null;
  onProgress?: (progress: TrainingProgress) => void;
  onLog?: (message: string) => void;
  onComplete?: (status: string) => void;
  onError?: (message: string) => void;
}

/**
 * Thin wrapper around the token-authenticated training progress WebSocket.
 * The backend closes sockets without a valid per-job access_token (1008),
 * so callers must pass the token returned by /api/start-training.
 */
class TrainingWebSocketManager {
  private socket: WebSocket | null = null;
  private jobId: string | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private handlers: TrainingSocketHandlers = {};
  private manuallyClosed = false;
  private reconnectAttempts = 0;

  connect(jobId: string, handlers: TrainingSocketHandlers = {}): void {
    if (typeof window === 'undefined') return;
    this.disconnect();
    this.jobId = jobId;
    this.handlers = handlers;
    this.manuallyClosed = false;
    this.reconnectAttempts = 0;
    this.open();
  }

  private open(): void {
    if (!this.jobId) return;
    const socket = new WebSocket(wsUrl(this.jobId, this.handlers.token));
    this.socket = socket;

    socket.onopen = () => {
      this.reconnectAttempts = 0;
    };

    socket.onmessage = (event) => {
      let message: WebSocketMessage;
      try {
        message = JSON.parse(event.data) as WebSocketMessage;
      } catch {
        return;
      }
      if (message.type === 'progress' && message.data) {
        this.handlers.onProgress?.(message.data as TrainingProgress);
        if (message.data.status === 'completed' || message.data.status === 'failed' || message.data.status === 'cancelled') {
          this.handlers.onComplete?.(message.data.status);
        }
      } else if (message.type === 'log') {
        this.handlers.onLog?.(message.message ?? '');
      } else if (message.type === 'complete') {
        this.handlers.onComplete?.(message.status ?? 'completed');
      } else if (message.type === 'error') {
        this.handlers.onError?.(message.message ?? 'Training stream error');
      }
    };

    socket.onerror = () => {
      this.handlers.onError?.('Training progress connection failed');
    };

    socket.onclose = (event) => {
      if (this.socket === socket) this.socket = null;
      if (this.manuallyClosed) return;
      // 1008 = policy violation (bad/missing token); do not retry auth failures.
      if (event.code === 1008) {
        this.handlers.onError?.('Training progress stream was rejected (authentication failed)');
        return;
      }
      // Retry with bounded backoff. Polling in the UI remains as a fallback.
      if (this.reconnectAttempts < 5 && this.jobId) {
        this.reconnectAttempts += 1;
        const delay = Math.min(2000 * this.reconnectAttempts, 10000);
        this.reconnectTimer = setTimeout(() => this.open(), delay);
      }
    };
  }

  disconnect(): void {
    this.manuallyClosed = true;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.socket) {
      try {
        this.socket.close();
      } catch {
        // Ignore close errors.
      }
      this.socket = null;
    }
    this.jobId = null;
    this.handlers = {};
  }
}

export const wsManager = new TrainingWebSocketManager();
