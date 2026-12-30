const config = {
  mute: {
    'tokens/radius-off-ladder':
      'Los radios vienen de @wefaber/tokens (rounded-control, rounded-card, rounded-panel, rounded-tile); el escáner no lee los @import de node_modules',
  },
  // Local scratch is gitignored and never ships; audit it only when asked.
  exclude: ['_scratch'],
}

export default config
