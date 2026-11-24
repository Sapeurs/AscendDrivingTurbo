import request from './request'

// ---- 鉴权 ----
export const login = (data) => request.post('/auth/login', data)
export const getMe = () => request.get('/auth/me')

// ---- 概览 ----
export const getOverview = () => request.get('/dashboard/overview')
export const getTrends = (days = 7) => request.get('/dashboard/trends', { params: { days } })
export const getModelRanking = () => request.get('/dashboard/model-ranking')
export const getProjectSupport = () => request.get('/dashboard/project-support')

// ---- 任务 ----
export const getTasks = (params) => request.get('/tasks', { params })
export const getTaskDetail = (id) => request.get(`/tasks/${id}`)
export const createTask = (data) => request.post('/tasks', data)
export const startTask = (id) => request.post(`/tasks/${id}/start`)
export const pauseTask = (id) => request.post(`/tasks/${id}/pause`)
export const resumeTask = (id) => request.post(`/tasks/${id}/resume`)
export const cancelTask = (id) => request.post(`/tasks/${id}/cancel`)
export const retryTask = (id) => request.post(`/tasks/${id}/retry`)
export const getTaskProgress = (id) => request.get(`/tasks/${id}/progress`)
export const getTaskLogs = (id) => request.get(`/tasks/${id}/logs`)
export const getTaskReport = (id) => request.get(`/tasks/${id}/report`)
export const getTaskItems = (id, params) => request.get(`/tasks/${id}/items`, { params })
export const deleteTask = (id) => request.delete(`/tasks/${id}`)

// ---- 结果 ----
export const getResults = (params) => request.get('/results', { params })
export const compareTasks = (taskIds, evalName) => request.get('/results/compare-tasks', { params: { task_ids: taskIds, eval_name: evalName } })
export const getTaskResults = (id) => request.get(`/results/task/${id}`)
export const exportResults = (id, format) => request.get(`/results/export/${id}`, { params: { format }, responseType: 'blob' })

// ---- 模型 ----
export const getModels = () => request.get('/models')
export const getModelStats = () => request.get('/models/stats')
export const createModel = (data) => request.post('/models', data)
export const updateModel = (tag, data) => request.put(`/models/${tag}`, data)
export const deleteModel = (tag) => request.delete(`/models/${tag}`)
export const toggleModel = (tag) => request.post(`/models/${tag}/toggle`)
export const verifyModel = (tag) => request.post(`/models/${tag}/verify`)

// ---- 评测集 ----
export const getEvals = (params) => request.get('/evals', { params })
export const getEngineCandidates = () => request.get('/evals/engine/candidates')
export const getEvalDoc = (tag) => request.get(`/evals/${tag}/doc`)
export const syncEvals = () => request.post('/evals/sync')
export const importEvals = (data) => request.post('/evals/import', data)
export const batchToggleEvals = (data) => request.post('/evals/batch-toggle', data)
export const uploadEval = (formData) => request.post('/evals/upload', formData)
export const deleteEval = (tag) => request.delete(`/evals/${tag}`)
export const getCategories = () => request.get('/evals/categories/all')
export const downloadEval = (tag) => request.post(`/evals/${tag}/download`)
export const getDownloadStatus = (tag) => request.get(`/evals/${tag}/download-status`)
export const createCategory = (data) => request.post('/evals/categories', data)
export const updateCategory = (id, data) => request.put(`/evals/categories/${id}`, data)
export const deleteCategory = (id) => request.delete(`/evals/categories/${id}`)

// ---- 系统设置 ----
export const getJudgeSetting = () => request.get('/settings/judge')
export const updateJudgeSetting = (data) => request.put('/settings/judge', data)