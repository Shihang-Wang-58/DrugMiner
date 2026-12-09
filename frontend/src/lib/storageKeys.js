export const getUserStorageSuffix = (user) => user?.id || user?.email || 'anonymous'

export const getChatStorageKeys = (user) => {
  const suffix = getUserStorageSuffix(user)
  return {
    CONVERSATIONS: `drugminer_conversations:${suffix}`,
    CURRENT_CONV: `drugminer_current_conversation:${suffix}`,
    PENDING_CONV: `drugminer_pending_conversation:${suffix}`,
  }
}
