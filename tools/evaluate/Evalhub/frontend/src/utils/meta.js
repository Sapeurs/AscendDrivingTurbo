// 平台共享的枚举元信息：任务类型 / 任务状态 / 模型类型 / 模态。

export const TASK_TYPES = [
  { value: 'llm', label: 'LLM', icon: 'ChatDotRound', desc: '语言理解 / 推理 / 知识 / 代码 / 数学', enabled: true, color: '#10b981', activeBg: '#d1fae5', activeText: '#065f46', activeBorder: '#6ee7b7' },
  { value: 'vlm', label: 'VLM', icon: 'Picture', desc: '图像理解 / 视觉推理 / OCR 文档', enabled: true, color: '#6d28d9', activeBg: '#ede9fe', activeText: '#6d28d9', activeBorder: '#c4b5fd' },
  { value: 'asr', label: 'ASR', icon: 'Microphone', desc: '语音识别 / 转写', enabled: true, color: '#f59e0b', activeBg: '#fff7ed', activeText: '#c2410c', activeBorder: '#fdba74' },
  { value: 'agent', label: 'Agent', icon: 'Monitor', desc: '函数调用 / 工具调用 / 多轮对话', enabled: true, color: '#0ea5e9', activeBg: '#e0f2fe', activeText: '#0369a1', activeBorder: '#7dd3fc' },
  { value: 'simulation', label: '仿真', icon: 'Compass', desc: '仿真场景评测', enabled: true, color: '#d97706', activeBg: '#fef3c7', activeText: '#92400e', activeBorder: '#fcd34d' },
  { value: 'human_eval', label: '人工评测', icon: 'UserFilled', desc: '人工打分评测', enabled: true, color: '#d97706', activeBg: '#fef3c7', activeText: '#92400e', activeBorder: '#fcd34d' }
]

export const TASK_TYPE_MAP = Object.fromEntries(TASK_TYPES.map((t) => [t.value, t]))

export const TASK_STATUS = {
  pending: { label: '待执行', type: 'info', color: '#94a3b8' },
  running: { label: '运行中', type: 'primary', color: '#8b5cf6' },
  paused: { label: '已暂停', type: 'warning', color: '#f59e0b' },
  completed: { label: '已完成', type: 'success', color: '#10b981' },
  failed: { label: '失败', type: 'danger', color: '#ef4444' },
  cancelled: { label: '已取消', type: 'warning', color: '#f59e0b' }
}

export const STATUS_ORDER = [
  { value: 'pending', label: '待执行', color: '#94a3b8' },
  { value: 'running', label: '运行中', color: '#8b5cf6' },
  { value: 'completed', label: '已完成', color: '#10b981' },
  { value: 'failed', label: '失败', color: '#ef4444' }
]

export const MODEL_TYPES = [
  { value: 'llm', label: 'LLM' },
  { value: 'vlm', label: 'VLM' },
  { value: 'asr', label: 'ASR' },
  { value: 'agent', label: 'Agent' }
]

export const MODALITY = {
  llm: 'LLM',
  vlm: 'VLM',
  asr: 'ASR',
  agent: 'Agent',
  vla: 'VLA'
}