import { defineStore } from 'pinia'
import { getModels, getModelStats, createModel, updateModel, deleteModel, toggleModel, verifyModel } from '../api'

export const useModelStore = defineStore('model', {
  state: () => ({
    items: [],
    stats: {},
    loading: false,
    filter: 'all'
  }),
  getters: {
    filtered: (state) => (state.filter === 'all' ? state.items : state.items.filter((m) => m.model_type === state.filter)),
    counts: (state) => {
      const c = { all: state.items.length, llm: 0, vlm: 0, asr: 0, agent: 0 }
      state.items.forEach((m) => { if (c[m.model_type] != null) c[m.model_type]++ })
      return c
    }
  },
  actions: {
    async fetch() {
      this.loading = true
      try {
        this.items = await getModels()
        this.stats = await getModelStats()
      } finally {
        this.loading = false
      }
    },
    async save(data) {
      if (data.model_tag && this.items.find((m) => m.model_tag === data.model_tag)) {
        return await updateModel(data.model_tag, data)
      }
      return await createModel(data)
    },
    async remove(tag) { await deleteModel(tag) },
    async toggle(tag) { await toggleModel(tag) },
    async verify(tag) { return await verifyModel(tag) }
  }
})