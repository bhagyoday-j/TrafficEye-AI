import { cn } from "@/lib/utils";
import { forwardRef, type ChangeEvent, type ReactNode, type Ref } from "react";

export interface SelectProps extends Omit<React.SelectHTMLAttributes<HTMLSelectElement>, "onChange"> {
  options: { value: string; label: string }[];
  placeholder?: string;
  onValueChange?: (value: string) => void;
}

const SelectField = forwardRef<HTMLSelectElement, SelectProps>(
  ({ className, options, placeholder = "Select...", value, onValueChange, ...props }, ref) => {
    const handleChange = (event: ChangeEvent<HTMLSelectElement>) => {
      onValueChange?.(event.target.value);
    };
    return (
      <div className="flex flex-col gap-1.5">
        <select
          className={cn(
            "flex h-9 w-full rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background file:border-0 file:bg-transparent file:text-sm file:font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-50",
            className,
          )}
          ref={ref}
          value={value ?? ""}
          onChange={handleChange}
          {...props}
        >
          <option value="">{placeholder}</option>
          {options.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
      </div>
    );
  },
);
SelectField.displayName = "SelectField";

export { SelectField };
