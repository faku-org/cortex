const NAME = 'Cortex'

/** The name, letter by letter: motion/letters.ts gives each its own weight near the pointer. */
export function Name() {
  return (
    <h1 className="word" aria-label={NAME}>
      {[...NAME].map((letter) => (
        <span
          key={letter}
          className="letter"
          data-letter={letter}
          aria-hidden="true"
        >
          <span>{letter}</span>
        </span>
      ))}
    </h1>
  )
}
