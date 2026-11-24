import { defineStore } from 'pinia'

export const useThemeStore = defineStore('theme', {
  state: () => ({
    dark: localStorage.getItem('evalhub_dark') === '1'
  }),
  actions: {
    toggle() {
      this.dark = !this.dark
      localStorage.setItem('evalhub_dark', this.dark ? '1' : '0')
      this.apply()
    },
    apply() {
      document.documentElement.classList.toggle('dark', this.dark)
    }
  }
})