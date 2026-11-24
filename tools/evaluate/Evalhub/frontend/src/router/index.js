import { createRouter, createWebHistory } from 'vue-router'

// 全部路由懒加载；元信息 meta 驱动标题 / 是否公开 / 是否仅管理员 / 是否嵌入态。
const routes = [
  {
    path: '/login',
    name: 'login',
    component: () => import('../views/Login.vue'),
    meta: { public: true, title: '登录' }
  },
  {
    path: '/',
    component: () => import('../layout/MainLayout.vue'),
    redirect: '/dashboard',
    children: [
      {
        path: 'dashboard',
        name: 'dashboard',
        component: () => import('../views/Dashboard.vue'),
        meta: { title: '概览' }
      },
      {
        path: 'tasks',
        name: 'tasks',
        component: () => import('../views/tasks/TaskList.vue'),
        meta: { title: '任务列表' }
      },
      {
        path: 'tasks/create',
        name: 'task-create',
        component: () => import('../views/tasks/TaskCreate.vue'),
        meta: { title: '创建任务', adminOnly: true }
      },
      {
        path: 'tasks/:id',
        name: 'task-detail',
        component: () => import('../views/tasks/TaskDetail.vue'),
        meta: { title: '任务详情' }
      },
      {
        path: 'tasks/:id/items',
        name: 'task-items',
        component: () => import('../views/tasks/TaskItems.vue'),
        meta: { title: '评测明细' }
      },
      {
        path: 'compare',
        name: 'compare',
        component: () => import('../views/compare/Compare.vue'),
        meta: { title: '结果分析' }
      },
      {
        path: 'models',
        name: 'models',
        component: () => import('../views/models/Models.vue'),
        meta: { title: '模型管理', adminOnly: true }
      },
      {
        path: 'evals',
        name: 'evals',
        component: () => import('../views/evals/Evals.vue'),
        meta: { title: '评测集管理', adminOnly: true }
      },
      {
        path: 'settings',
        name: 'settings',
        component: () => import('../views/settings/Settings.vue'),
        meta: { title: '系统设置', adminOnly: true }
      }
    ]
  },
  // 嵌入路由：渲染时不带平台外壳，供外部容器嵌入。
  {
    path: '/embed/task/:id',
    name: 'embed-task',
    component: () => import('../views/tasks/TaskDetail.vue'),
    meta: { title: '任务详情', embed: true }
  },
  {
    path: '/embed/compare',
    name: 'embed-compare',
    component: () => import('../views/compare/Compare.vue'),
    meta: { title: '结果分析', embed: true }
  },
  { path: '/:pathMatch(.*)*', redirect: '/dashboard' }
]

const router = createRouter({
  // dev 为 '/'（对应 vite base），生产构建为 '/evaluate/'
  history: createWebHistory(import.meta.env.BASE_URL),
  routes
})

router.beforeEach(async (to) => {
  document.title = to.meta.title ? `${to.meta.title} - EvalHub` : 'EvalHub 模型评测平台'

  // 已登录再访问登录页则回首页
  if (to.path === '/login') {
    const token = localStorage.getItem('evalhub_token')
    if (token) return '/dashboard'
    return true
  }

  // 公开页放行
  if (to.meta.public) return true

  const token = localStorage.getItem('evalhub_token')
  if (!token) {
    return { path: '/login', query: { redirect: to.fullPath } }
  }

  // 仅管理员页面对非管理员重定向首页
  const role = localStorage.getItem('evalhub_role') || ''
  if (to.meta.adminOnly && role !== 'admin') {
    return '/dashboard'
  }

  // 首次进入按需拉取当前用户信息（无缓存身份时）
  if (!localStorage.getItem('evalhub_username')) {
    try {
      const { useUserStore } = await import('../stores/user')
      await useUserStore().fetchMe()
    } catch (_) {
      /* 401 已由拦截器统一处理 */
    }
  }
  return true
})

export default router