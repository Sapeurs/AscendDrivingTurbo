import { reactive } from 'vue'

// 跨页面共享的外壳上下文：详情页/列表页通过它把主操作按钮挂到顶栏，
// 避免把「启动/停止/视角切换」等操作按钮塞回每个页面内部。
export const appContext = reactive({
  actionLabel: '',
  actionIcon: '',
  actionLoading: false,
  onAction: null
})

export function setHeaderAction({ label, icon = '', loading = false, onAction }) {
  appContext.actionLabel = label
  appContext.actionIcon = icon
  appContext.actionLoading = loading
  appContext.onAction = onAction
}

export function clearHeaderAction() {
  appContext.actionLabel = ''
  appContext.actionIcon = ''
  appContext.actionLoading = false
  appContext.onAction = null
}