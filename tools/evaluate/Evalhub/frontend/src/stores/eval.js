import { defineStore } from 'pinia'
import { getEvals, getCategories, createCategory, updateCategory, deleteCategory, deleteEval } from '../api'

export const useEvalStore = defineStore('eval', {
  state: () => ({
    items: [],
    categories: [],
    loading: false,
    filters: { modality: '', source: '', search: '' }
  }),
  getters: {
    sources() {
      const set = new Set()
      this.items.forEach((e) => e.source_type && set.add(e.source_type))
      return [...set]
    },
    // 按领域（category_name_zh 优先，兜底模态）分组
    groups() {
      const map = new Map()
      this.items.forEach((e) => {
        const key = e.category_name_zh || e.modality || '未分类'
        if (!map.has(key)) map.set(key, [])
        map.get(key).push(e)
      })
      return [...map.entries()].map(([name, list]) => ({ name, list }))
    }
  },
  actions: {
    async fetch() {
      this.loading = true
      try {
        this.items = await getEvals(this.filters)
        this.categories = await getCategories()
      } finally {
        this.loading = false
      }
    },
    async fetchCategories() {
      this.categories = await getCategories()
    },
    async addCategory(data) { return await createCategory(data) },
    async editCategory(id, data) { return await updateCategory(id, data) },
    async removeCategory(id) { await deleteCategory(id) },
    async removeEval(tag) { await deleteEval(tag) }
  }
})