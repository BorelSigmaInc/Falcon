export function ArrowIcon({ color = "#3C28E3" }: { color?: string }) {
  return (
    <svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden>
      <path
        d="M10 2L1 11"
        stroke={color}
        strokeWidth="1.5"
        strokeMiterlimit="10"
        strokeLinecap="square"
        strokeLinejoin="round"
      />
      <path
        d="M5.625 1.125H10.875V6.375"
        stroke={color}
        strokeWidth="1.5"
        strokeMiterlimit="10"
        strokeLinecap="square"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function MaskText({ children }: { children: string }) {
  return (
    <span className="mask">
      <span className="orig">{children}</span>
      <span className="clone">{children}</span>
    </span>
  );
}

export function ActionButton({
  children,
  type = "button",
  disabled,
  onClick,
}: {
  children: string;
  type?: "submit" | "button";
  disabled?: boolean;
  onClick?: () => void;
}) {
  return (
    <button className="btn" type={type} disabled={disabled} onClick={onClick}>
      <span className="p-16 c-black">
        <MaskText>{children}</MaskText>
      </span>
      <span className="icon-arrow">
        <ArrowIcon />
      </span>
    </button>
  );
}
