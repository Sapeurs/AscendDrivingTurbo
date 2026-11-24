import { defineStore } from 'pinia'
import { login as loginApi, getMe } from '../api'

export const useUserStore = defineStore('user', {
  state: () => ({
    token: localStorage.getItem('evalhub_token') || '',
    username: localStorage.getItem('evalhub_username') || '',
    role: localStorage.getItem('evalhub_role') || ''
  }),
  getters: {
    isAdmin: (state) => state.role === 'admin',
    loggedIn: (state) => !!state.token
  },
  actions: {
    async login(username, password) {
      const data = await loginApi({ username, password })
      this.token = data.access_token
      this.username = data.username
      this.role = data.role
      localStorage.setItem('evalhub_token', data.access_token)
      localStorage.setItem('evalhub_username', data.username)
      localStorage.setItem('evalhub_role', data.role)
      return data
    },
    async fetchMe() {
      const data = await getMe()
      this.username = data.username
      this.role = data.role
      localStorage.setItem('evalhub_username', data.username)
      localStorage.setItem('evalhub_role', data.role)
      return data
    },
    logout() {
      this.token = ''
      this.username = ''
      this.role = ''
      localStorage.removeItem('evalhub_token')
      localStorage.removeItem('evalhub_username')
      localStorage.removeItem('evalhub_role')
    }
  }
})