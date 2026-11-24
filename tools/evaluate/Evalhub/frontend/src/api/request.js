import axios from 'axios'
import { ElMessage } from 'element-plus'
import router from '../router'

// 全局唯一 axios 实例：统一基础路径 + 较长超时（评测请求耗时长）。
// dev 下 BASE_URL 为 '/'，生产构建为 '/evaluate/'，由 vite proxy/nginx 转发到后端。
const request = axios.create({
  baseURL: import.meta.env.BASE_URL + 'api/v1',
  timeout: 120000
})

// 慢请求告警阈值（毫秒），仅开发环境生效。
const SLOW_THRESHOLD = 5000

// ---- 401 刷新与并发请求排队（避免多点同时跳登录）----
let isRefreshing = false
let pendingQueue = []

// 统一错误分类器：接口 code / HTTP status → 用户可读提示。
function classifyBusiness(code) {
  switch (code) {
    case 400: return '请求参数有误'
    case 401: return '登录已过期，请重新登录'
    case 403: return '没有操作权限'
    case 404: return '资源不存在'
    case 409: return '资源冲突或已存在'
    case 500: return '服务内部错误'
    default: return '请求失败'
  }
}

function classifyHttp(status) {
  switch (status) {
    case 401: return '登录已过期，请重新登录'
    case 403: return '没有操作权限'
    case 404: return '接口不存在'
    case 422: return '参数校验失败'
    case 500: return '服务器异常'
    case 502: case 503: case 504: return '服务不可用'
    default: return `请求失败（${status}）`
  }
}

function flushQueue(error) {
  const q = pendingQueue
  pendingQueue = []
  q.forEach(({ reject }) => reject(error))
}

// 触发登出并跳转登录（幂等，仅在首次触发时跳转）。
function redirectToLogin(message) {
  localStorage.removeItem('evalhub_token')
  localStorage.removeItem('evalhub_username')
  localStorage.removeItem('evalhub_role')
  if (router.currentRoute.value.path !== '/login') {
    router.push({ path: '/login', query: { redirect: router.currentRoute.value.fullPath } })
  }
  ElMessage.error(message)
}

function handle401(config) {
  if (isRefreshing) {
    // 已有刷新流程在进行：本次请求挂起排队，刷新结束后统一结算。
    return new Promise((resolve, reject) => {
      pendingQueue.push({
        resolve,
        reject,
        config,
        retry: () => request.request(config)
      })
    })
  }

  isRefreshing = true
  const message = '登录已过期，请重新登录'
  // 当前后端为纯 access_token 方案，无独立 refresh 端点；
  // 这里保留刷新占位与排队机制，token 失效时统一登出重定向。
  redirectToLogin(message)
  flushQueue(new Error(message))
  isRefreshing = false
  return Promise.reject(new Error(message))
}

request.interceptors.request.use((config) => {
  config._start = Date.now()
  const token = localStorage.getItem('evalhub_token')
  if (token) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

request.interceptors.response.use(
  (response) => {
    if (import.meta.env.DEV) {
      const cost = Date.now() - (response.config._start || Date.now())
      if (cost > SLOW_THRESHOLD) {
        console.warn(`[慢请求] ${response.config.url} 耗时 ${cost}ms`)
      }
    }

    const res = response.data
    // 后端约定 ApiResponse{code, message, data}：code 非 200 一律拒绝，业务层直接拿 data。
    if (res && typeof res === 'object' && 'code' in res) {
      if (res.code === 200) {
        return res.data
      }
      const message = res.message || classifyBusiness(res.code)
      if (res.code === 401) {
        return handle401(response.config)
      }
      ElMessage.error(message)
      return Promise.reject(new Error(message))
    }
    return res
  },
  (error) => {
    const { response, code } = error
    if (code === 'ECONNABORTED') {
      ElMessage.error('请求超时，请稍后重试')
      return Promise.reject(new Error('请求超时'))
    }
    if (!response) {
      ElMessage.error('网络错误，请检查后端服务是否已启动')
      return Promise.reject(new Error('网络错误'))
    }
    if (response.status === 401) {
      return handle401(error.config)
    }
    const message = classifyHttp(response.status)
    ElMessage.error(message)
    return Promise.reject(new Error(message))
  }
)

export default request