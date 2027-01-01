import { ModelInfo, LoraInfo } from '../types';

export interface ComfyUIStatus {
  online: boolean;
  status: 'connected' | 'offline' | 'error';
  url: string;
  stats?: Record<string, any>;
  error?: string;
}

export interface ComfyUIPromptResponse {
  prompt_id: string;
  number?: number;
  node_errors?: Record<string, any>;
}

export interface ComfyUIQueueResponse {
  queue_running: any[];
  queue_pending: any[];
}

export class ComfyUIAdapter {
  private baseUrl: string;

  constructor(baseUrl: string = '/api/comfyui') {
    this.baseUrl = baseUrl.replace(/\/$/, '');
  }

  /**
   * Check ComfyUI server connectivity and telemetry.
   */
  async checkStatus(): Promise<ComfyUIStatus> {
    try {
      const res = await fetch(`${this.baseUrl}/status`);
      if (res.ok) {
        const data = await res.json();
        return {
          online: Boolean(data.online),
          status: data.online ? 'connected' : 'offline',
          url: data.url || 'http://127.0.0.1:8188',
          stats: data.stats,
          error: data.error,
        };
      }
      return {
        online: false,
        status: 'error',
        url: 'http://127.0.0.1:8188',
        error: `HTTP ${res.status}: ${res.statusText}`,
      };
    } catch (err: any) {
      return {
        online: false,
        status: 'offline',
        url: 'http://127.0.0.1:8188',
        error: err.message || 'Network unreachable',
      };
    }
  }

  /**
   * Fetch available model checkpoints from connected ComfyUI.
   */
  async getCheckpoints(): Promise<ModelInfo[]> {
    try {
      const res = await fetch(`${this.baseUrl}/checkpoints`);
      if (res.ok) {
        return await res.json();
      }
      return [];
    } catch (err) {
      console.warn('Failed to fetch checkpoints from ComfyUI adapter:', err);
      return [];
    }
  }

  /**
   * Fetch available LoRAs from connected ComfyUI.
   */
  async getLoras(): Promise<LoraInfo[]> {
    try {
      const res = await fetch(`${this.baseUrl}/loras`);
      if (res.ok) {
        return await res.json();
      }
      return [];
    } catch (err) {
      console.warn('Failed to fetch LoRAs from ComfyUI adapter:', err);
      return [];
    }
  }

  /**
   * Submit workflow prompt graph to ComfyUI.
   */
  async submitPrompt(promptGraph: Record<string, any>, clientId?: string): Promise<ComfyUIPromptResponse> {
    const res = await fetch(`${this.baseUrl}/prompt`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt: promptGraph, client_id: clientId }),
    });
    if (!res.ok) {
      const errorText = await res.text();
      throw new Error(`ComfyUI prompt submission failed: ${errorText}`);
    }
    return await res.json();
  }

  /**
   * Poll execution history for prompt ID.
   */
  async getHistory(promptId: string): Promise<Record<string, any>> {
    const res = await fetch(`${this.baseUrl}/history/${promptId}`);
    if (!res.ok) {
      throw new Error(`Failed to fetch history for prompt ${promptId}`);
    }
    return await res.json();
  }

  /**
   * Inspect active and pending queue items in ComfyUI.
   */
  async getQueue(): Promise<ComfyUIQueueResponse> {
    const res = await fetch(`${this.baseUrl}/queue`);
    if (!res.ok) {
      throw new Error('Failed to query ComfyUI queue');
    }
    return await res.json();
  }

  /**
   * Send interrupt signal to abort active generation.
   */
  async interrupt(): Promise<boolean> {
    try {
      const res = await fetch(`${this.baseUrl}/interrupt`, { method: 'POST' });
      if (res.ok) {
        const data = await res.json();
        return Boolean(data.interrupted);
      }
      return false;
    } catch {
      return false;
    }
  }

  /**
   * Upload source image for Image-to-Image workflow.
   */
  async uploadImage(file: File, overwrite: boolean = true): Promise<{ name: string; subfolder?: string }> {
    const formData = new FormData();
    formData.append('image', file);
    formData.append('overwrite', String(overwrite));

    const res = await fetch(`${this.baseUrl}/upload`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) {
      throw new Error('Failed to upload image to ComfyUI');
    }
    return await res.json();
  }

  /**
   * Get direct view URL for completed generated image.
   */
  getViewUrl(filename: string, subfolder: string = '', type: string = 'output'): string {
    return `${this.baseUrl}/view?filename=${encodeURIComponent(filename)}&subfolder=${encodeURIComponent(
      subfolder
    )}&type=${encodeURIComponent(type)}`;
  }
}

export const comfyUI = new ComfyUIAdapter();
