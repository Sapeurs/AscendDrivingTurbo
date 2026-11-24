<script setup>
import { computed, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessageBox } from 'element-plus'
import { useThemeStore } from '../stores/theme'
import { useUserStore } from '../stores/user'
import { appContext } from '../stores/app'

const route = useRoute()
const router = useRouter()
const theme = useThemeStore()
const user = useUserStore()

const collapsed = ref(false)

// 菜单按「模型评测 / 数据管理」分组；adminOnly 项按角色显隐。
const menuGroups = computed(() => [
  {
    title: '模型评测',
    items: [
      { path: '/dashboard', title: '概览', icon: 'Odometer' },
      { path: '/tasks', title: '任务列表', icon: 'List' },
      { path: '/tasks/create', title: '创建任务', icon: 'Plus', adminOnly: true },
      { path: '/compare', title: '结果分析', icon: 'DataAnalysis' }
    ]
  },
  {
    title: '数据管理',
    items: [
      { path: '/models', title: '模型管理', icon: 'Cpu', adminOnly: true },
      { path: '/evals', title: '评测集管理', icon: 'Collection', adminOnly: true },
      { path: '/settings', title: '系统设置', icon: 'Setting', adminOnly: true }
    ]
  }
].map((g) => ({
  ...g,
  items: g.items.filter((it) => !it.adminOnly || user.isAdmin)
})).filter((g) => g.items.length))

const activeMenu = computed(() => route.meta.activeMenu || route.path)

const breadcrumbs = computed(() => {
  const list = [{ title: '首页', path: '/dashboard' }]
  if (route.meta.title && route.path !== '/dashboard') {
    list.push({ title: route.meta.title, path: route.path })
  }
  return list
})

async function handleCommand(cmd) {
  if (cmd === 'logout') {
    await ElMessageBox.confirm('确定退出登录？', '提示', { type: 'warning' })
    user.logout()
    router.push('/login')
  }
}
</script>

<template>
  <el-container class="layout">
    <!-- 侧边栏 -->
    <el-aside :width="collapsed ? '64px' : '220px'" class="aside">
      <div class="aside-inner">
        <div class="logo" :class="{ collapsed }">
          <span class="logo-mark brand-gradient">E</span>
          <template v-if="!collapsed">
            <span class="logo-title">EvalHub</span>
            <span class="logo-sub">模型评测平台</span>
          </template>
        </div>

        <el-menu :default-active="activeMenu" router :collapse="collapsed" class="menu" :collapse-transition="false">
          <template v-for="group in menuGroups" :key="group.title">
            <div v-if="!collapsed" class="menu-group-title">{{ group.title }}</div>
            <el-menu-item v-for="m in group.items" :key="m.path" :index="m.path">
              <el-icon><component :is="m.icon" /></el-icon>
              <template #title>{{ m.title }}</template>
            </el-menu-item>
          </template>
        </el-menu>

        <!-- 底部用户区 -->
        <div class="user-area">
          <el-dropdown trigger="click" @command="handleCommand">
            <div class="user-chip">
              <el-avatar :size="30" class="brand-gradient-avatar">{{ (user.username || 'U')[0].toUpperCase() }}</el-avatar>
              <div v-if="!collapsed" class="user-meta">
                <div class="user-name">
                  {{ user.username || '用户' }}
                  <el-tag v-if="user.isAdmin" size="small" type="warning" effect="plain">管理员</el-tag>
                </div>
              </div>
            </div>
            <template #dropdown>
              <el-dropdown-menu>
                <el-dropdown-item command="logout">退出登录</el-dropdown-item>
              </el-dropdown-menu>
            </template>
          </el-dropdown>
        </div>
      </div>
    </el-aside>

    <el-container>
      <!-- 顶栏 -->
      <el-header class="header">
        <div class="header-left">
          <el-icon class="collapse-btn" @click="collapsed = !collapsed">
            <component :is="collapsed ? 'Expand' : 'Fold'" />
          </el-icon>
          <el-breadcrumb separator="/">
            <el-breadcrumb-item v-for="(b, i) in breadcrumbs" :key="i" :to="i < breadcrumbs.length - 1 ? { path: b.path } : undefined">
              {{ b.title }}
            </el-breadcrumb-item>
          </el-breadcrumb>
        </div>

        <div class="header-right">
          <!-- 跨页面共享的主操作按钮（由各页面经 appContext 注入） -->
          <el-button
            v-if="appContext.actionLabel"
            type="primary"
            class="brand-gradient"
            :icon="appContext.actionIcon"
            :loading="appContext.actionLoading"
            @click="appContext.onAction && appContext.onAction()"
          >
            {{ appContext.actionLabel }}
          </el-button>

          <el-switch
            :model-value="theme.dark"
            @change="theme.toggle"
            inline-prompt
            active-icon="Moon"
            inactive-icon="Sunny"
          />
        </div>
      </el-header>

      <!-- 内容区：keep-alive 缓存个别需保留状态的页面 -->
      <el-main class="main">
        <router-view v-slot="{ Component }">
          <transition name="page" mode="out-in">
            <keep-alive :include="['Dashboard', 'TaskList', 'Models', 'Evals', 'Compare']">
              <component :is="Component" />
            </keep-alive>
          </transition>
        </router-view>
      </el-main>
    </el-container>
  </el-container>
</template>

<style scoped>
.layout {
  height: 100%;
}

/* ---- 侧边栏：纯白底 ---- */
.aside {
  background: var(--bg-color);
  border-right: 1px solid #e4e7ed;
  transition: width var(--transition-sidebar);
}
.aside-inner {
  height: 100%;
  display: flex;
  flex-direction: column;
}
.logo {
  height: var(--header-height);
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 0 14px;
  border-bottom: 1px solid #e4e7ed;
  flex-shrink: 0;
}
.logo.collapsed {
  justify-content: center;
  padding: 0;
}
.logo-mark {
  width: 28px;
  height: 28px;
  border-radius: 6px;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #fff;
  font-weight: 700;
  font-size: 14px;
  flex-shrink: 0;
}
.logo-title {
  font-size: 15px;
  font-weight: 700;
  color: var(--text-primary);
}
.logo-sub {
  font-size: 11px;
  color: var(--text-secondary);
  display: block;
}

/* ---- 菜单 ---- */
.menu {
  border-right: none;
  flex: 1;
  overflow-y: auto;
  overflow-x: hidden;
  padding: 4px 0;
}
.menu-group-title {
  padding: 12px 16px 4px;
  font-size: 11px;
  font-weight: 600;
  color: #909399;
}

/* ---- 用户区 ---- */
.user-area {
  padding: 10px 12px;
  border-top: 1px solid #e4e7ed;
  flex-shrink: 0;
}
.user-chip {
  display: flex;
  align-items: center;
  gap: 8px;
  cursor: pointer;
  padding: 4px 6px;
  border-radius: var(--radius-sm);
  transition: background var(--transition-fast);
}
.user-chip:hover {
  background: #f5f7fa;
}
.user-meta {
  min-width: 0;
}
.user-name {
  display: flex;
  align-items: center;
  gap: 4px;
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
}

/* ---- 顶栏 ---- */
.header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  border-bottom: 1px solid #e4e7ed;
  height: var(--header-height);
  padding: 0 16px;
  background: var(--bg-color);
  box-shadow: var(--shadow-header);
  flex-shrink: 0;
}
.header-left {
  display: flex;
  align-items: center;
  gap: 12px;
}
.collapse-btn {
  font-size: 18px;
  cursor: pointer;
  color: #606266;
  transition: color var(--transition-fast);
}
.collapse-btn:hover {
  color: var(--primary-color);
}
.header-right {
  display: flex;
  align-items: center;
  gap: 12px;
}

/* ---- 内容区 ---- */
.main {
  background: var(--bg-page);
  padding: 16px;
  overflow-y: auto;
}
.brand-gradient-avatar {
  background: var(--brand-gradient);
  font-weight: 600;
  color: #fff;
}
</style>