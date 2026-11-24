import { defineStore } from 'pinia'
import { getTasks, createTask, startTask, pauseTask, resumeTask, cancelTask, retryTask, deleteTask } from '../api'

export const useTaskStore = defineStore('task', {
  state: () => ({
    items: [],
    total: 0,
    loading: false,
    filters: { status: '', task_type: '', search: '' },
    page: 1,
    pageSize: 10,
    // 类型计数（chip 筛选用）
    typeCounts: {}
  }),
  getters: {
    // 已完成任务（对比/详情用）
    completed: (state) => state.items.filter((t) => t.status === 'completed')
  },
  actions: {
    async fetch() {
      this.loading = true
      try {
        const data = await getTasks({
          ...this.filters,
          page: this.page,
          page_size: this.pageSize
        })
        this.items = Array.isArray(data) ? data : (data.items || [])
        this.total = Array.isArray(data) ? data.length : (data.total || 0)
      } finally {
        this.loading = false
      }
      return this.items
    },
    // 并发查询各类型的 total，用于 chip 计数。
    async fetchTypeCounts() {
      const types = ['llm', 'vlm', 'asr', 'agent', 'simulation', 'human_eval']
      const results = await Promise.all(
        types.map((t) => getTasks({ task_type: t, page: 1, page_size: 1 }))
      )
      const counts = {}
      results.forEach((data, i) => {
        counts[types[i]] = Array.isArray(data) ? data.length : (data.total || 0)
      })
      const all = await getTasks({ page: 1, page_size: 1 })
      counts.all = Array.isArray(all) ? all.length : (all.total || 0)
      this.typeCounts = counts
      return counts
    },
    async remove(id) {
      await deleteTask(id)
      // 乐观更新：立即从本地列表移除
      this.items = this.items.filter((t) => t.id !== id)
      this.total = Math.max(0, this.total - 1)
    },
    async create(payload) { return await createTask(payload) },
    async start(id) { await startTask(id) },
    async pause(id) { await pauseTask(id) },
    async resume(id) { await resumeTask(id) },
    async cancel(id) { await cancelTask(id) },
    async retry(id) { await retryTask(id) }
  }
})