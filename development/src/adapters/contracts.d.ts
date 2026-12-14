/** 构建时的模块协议 v1。index.js 默认导出下列实现之一，可在 JS 里用 @type 引用。 */
export type Mode = 'standard' | 'blind' | 'smart'
export type MaybePromise<T> = T | Promise<T>
export interface AssetRef {
  name: string
  sha256: string
}
export interface Metadata {
  api: 1
  id: string
  label: string
  priority?: number
}
export interface PuzzleMetadata extends Metadata { modes: Mode[] }
export interface DecoderMetadata extends Metadata { puzzle: string; files?: AssetRef[] }
export interface ComputeMetadata extends Metadata { auto?: boolean; files?: AssetRef[] }

export interface Target {
  scramble: string
  initial: string
}
export interface Puzzle {
  generate(): Target
  parse(text: string): Target
  render(state: string, flat?: boolean): Element
  apply(state: string, move: string): string
  isSolved(state: string): boolean
}

export interface CameraInfo {
  readonly label: string
  readonly kind: string
  readonly port?: string
}
export interface RequestedFormat {
  readonly device: CameraInfo
  readonly width: number
  readonly height: number
  readonly fps: number
}
export interface CameraHandle {
  stream: MediaStream
  close?(): MaybePromise<void>
}
export interface CameraAdapter {
  source: 'builtin' | 'external' | 'computer'
  matches?(device: CameraInfo): boolean
  ports?: {id:string; label:string}[]
  formats?: string[]
  constraints?(request: RequestedFormat): MediaTrackConstraints[]
  open?(request: {
    request: RequestedFormat
    constraints: MediaTrackConstraints
    getStream(): Promise<MediaStream>
    active(): boolean
  }): MaybePromise<MediaStream | CameraHandle>
}

export interface Capabilities {
  platform: string
  cores: number
  memoryGB: number
  webgpu: boolean
  videoEncoder: boolean
  videoFrame: boolean
  mediaRecorder: boolean
  offscreenCanvas: boolean
}
export interface PlatformSettings {
  encoders: ['avc' | 'vp8', HardwareAcceleration][]
  bufferMiB: number
  bufferSeconds: number
  maxPending: number
  inferenceQueue: number
  previewMs: number
}
export interface PlatformAdapter extends Partial<PlatformSettings> {
  matches(caps: Readonly<Capabilities>): boolean
  tune?(caps: Readonly<Capabilities>): Partial<PlatformSettings>
}

export interface Tensor {
  type: string
  dims: readonly number[]
  data: ArrayBufferView
}
export interface Session {
  run(inputs: Record<string,Tensor>): MaybePromise<Record<string,Tensor>>
  release?(): MaybePromise<void>
}
export interface Backend {
  description?: string
  open(bytes: Uint8Array, key: string): MaybePromise<Session>
  release?(): MaybePromise<void>
}
export interface ComputeAdapter {
  batch?: {live:number; file:number}
  create(ctx: {
    navigator: Pick<Navigator,'hardwareConcurrency'> & {gpu?: unknown}
    onnx(provider: string, description?: string): Promise<Backend>
    bytes(name: string): Promise<Uint8Array>
  }): MaybePromise<Backend>
}
export interface ComputePool {
  open(key: string, read: () => Promise<Uint8Array>): Promise<Session>
  batch(live: boolean): number
  describe(): {
    provider?: string
    providerLabel?: string
    adapter: string
    models: string[]
    reason: string
  }
}
export interface Frame {
  /** 从首个画面 PTS 开始的秒数，含观察期。 */
  sec: number
  index: number
  width: number
  height: number
  /** 仅在 visit 的本次回调内有效，参数同 CanvasRenderingContext2D.drawImage 去掉 image。 */
  draw(ctx: OffscreenCanvasRenderingContext2D, ...coords: number[]): void
}
export interface DecodeContext {
  readonly puzzleId: string
  readonly initial: string
  readonly seconds: number
  visit(take: (frame: Frame) => MaybePromise<void>, options?: {stride?: number}): Promise<number>
  bytes(name: string): Promise<Uint8Array>
  compute(probe?: (device: ComputePool) => MaybePromise<void>): Promise<ComputePool>
}
export interface Decoder {
  decode(context: Readonly<DecodeContext>): MaybePromise<{
    events: {move:string;sec:number}[]
  }>
}
